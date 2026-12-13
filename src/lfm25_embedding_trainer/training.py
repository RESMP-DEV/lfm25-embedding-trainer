from __future__ import annotations

import hashlib
import json
import math
import random
import time
import tomllib
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal, cast

import numpy as np

from .data import _query_identifier
from .modeling import (
    TRAINABLE_MODULES,
    EmbeddingEncoder,
    apply_trainable_modules,
    convert_to_float8,
    enforce_precision_dtypes,
    resolve_device,
    resolve_load_dtype,
)

OPTIMIZER_ADAMW = "adamw"
OPTIMIZER_ADAMW8BIT = "adamw8bit"
TRAINING_STATE_NAME = "training-state.pt"
TRAINING_POSITION_NAME = "training-position.json"
SUPPORTED_OPTIMIZERS: tuple[str, ...] = (OPTIMIZER_ADAMW, OPTIMIZER_ADAMW8BIT)


@dataclass(slots=True)
class TrainConfig:
    model_id: str
    model_revision: str
    max_length: int
    batch_size: int
    learning_rate: float
    weight_decay: float
    warmup_ratio: float
    epochs: int
    temperature: float
    gradient_accumulation_steps: int
    seed: int
    max_steps: int | None = None
    log_every_steps: int = 10
    precision: Literal["fp32", "fp16", "bf16", "bf16_mixed", "fp8"] = "fp32"
    fp16_initial_scale: float = 128.0
    # Which parameters train. ``no_conv`` freezes the conv blocks.
    train_modules: Literal["all", "no_conv"] = "all"
    # LoRA adapters on every projection; 0 trains the full model.
    lora_r: int = 0
    # 0 means 2 * lora_r, the invariant this repository measured on LFM3.
    lora_alpha: int = 0
    lora_dropout: float = 0.05
    # Cap on the mined hard negatives used per row; 0 keeps them all.
    max_negatives: int = 0
    model_type: Literal["embed", "rerank"] = "embed"
    teacher_kl_weight: float = 0.0
    teacher_model_id: str | None = None
    teacher_model_revision: str | None = None
    teacher_temperature: float = 1.0
    rerank_instruction: str | None = None
    rerank_max_negatives: int = 8
    gradient_checkpointing: bool = False
    checkpoint_every_steps: int = 0
    validate_every_steps: int = 0
    optimizer: str = OPTIMIZER_ADAMW

    # Resumable training for runtimes that can be taken away (Colab).
    # ``resume_from`` is a checkpoint directory holding the encoder and
    # ``training-state.pt``; ``stop_after_steps`` ends the run that many
    # optimizer steps after the resume point, at a saved checkpoint.
    resume_from: str | None = None
    stop_after_steps: int = 0

    def __post_init__(self) -> None:
        if self.optimizer not in SUPPORTED_OPTIMIZERS:
            raise ValueError(
                f"unknown optimizer {self.optimizer!r}; "
                f"supported optimizers: {', '.join(SUPPORTED_OPTIMIZERS)}"
            )
        if self.train_modules not in TRAINABLE_MODULES:
            raise ValueError(
                f"unknown train_modules {self.train_modules!r}; "
                f"supported: {', '.join(TRAINABLE_MODULES)}"
            )
        if self.max_negatives < 0:
            raise ValueError("max_negatives must be zero or positive")
        if self.lora_r < 0 or (self.lora_r == 0 and self.lora_alpha):
            raise ValueError("lora_alpha is only meaningful with a positive lora_r")
        if self.lora_r and not self.lora_alpha:
            self.lora_alpha = 2 * self.lora_r

    @classmethod
    def load(cls, path: Path) -> TrainConfig:
        with path.open("rb") as handle:
            return cls(**tomllib.load(handle))


@dataclass(slots=True)
class TrackingConfig:
    mode: Literal["disabled", "offline", "online"] = "disabled"
    project: str = "lfm25-embedding-trainer"
    entity: str | None = None
    run_name: str | None = None
    group: str | None = None


PairRecord = tuple[str, str, str, str, tuple[tuple[str, str], ...]]


# Numeric helpers that work on numpy arrays and torch tensors alike. Training
# runs on a CUDA host where torch is available, while the unit tests run on a
# host where torch is blocked, so the score and loss math is written once
# against this shim instead of being duplicated per backend.


def backend_exp(value: Any) -> Any:
    """Exponential that keeps torch tensors differentiable."""
    method = getattr(value, "exp", None)
    return method() if callable(method) else np.exp(value)


def backend_log(value: Any) -> Any:
    """Natural logarithm that keeps torch tensors differentiable."""
    method = getattr(value, "log", None)
    return method() if callable(method) else np.log(value)


def backend_log1p(value: Any) -> Any:
    """``log(1 + value)`` that keeps torch tensors differentiable."""
    method = getattr(value, "log1p", None)
    return method() if callable(method) else np.log1p(value)


def backend_maximum(left: Any, right: Any) -> Any:
    """Elementwise maximum across numpy arrays and torch tensors."""
    method = getattr(left, "maximum", None)
    return method(right) if callable(method) else np.maximum(left, right)


def backend_sum(value: Any) -> Any:
    """Total sum across numpy arrays and torch tensors."""
    return value.sum()


def backend_mean(value: Any) -> Any:
    """Mean across numpy arrays and torch tensors."""
    return value.mean()


def backend_max(value: Any) -> Any:
    """Largest element across numpy arrays and torch tensors."""
    return value.max()


def backend_softplus(value: Any) -> Any:
    """``log(1 + exp(value))`` that stays finite for large magnitudes."""
    return backend_maximum(value, 0) + backend_log1p(backend_exp(-abs(value)))


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        while chunk := handle.read(1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def _write_progress(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(path.suffix + ".partial")
    partial.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    partial.replace(path)


def _due(step: int, every: int, total_steps: int) -> bool:
    """Report whether a periodic action fires at this optimizer step.

    ``every`` of zero disables the action. The final step never fires it,
    because training saves and validates once more after the loop.
    """
    return every > 0 and step % every == 0 and step < total_steps


def _identity_key(source: object, identifier: object) -> str:
    """Encode a namespaced identity without delimiter collisions."""
    return json.dumps([str(source), str(identifier)], ensure_ascii=False, separators=(",", ":"))


def read_negative_references(row: dict[str, Any]) -> tuple[tuple[str, str], ...]:
    """Read the optional per-record negatives as (text, document key) pairs.

    A mined negative is a document reference with the same shape as the
    positive document: ``source`` names the corpus namespace, ``source_id``
    identifies the document inside it, and ``text`` holds the body.  Such a
    negative keeps the document identity of the positive it mirrors, so a
    document that is a positive for one query and a mined negative for another
    never lands in the denominator of the query that knows it as relevant.  A
    plain string negative keeps a namespaced key that can never match a
    positive.
    """
    raw = row.get("negatives")
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("negatives must be a list of documents")
    references: list[tuple[str, str]] = []
    for index, item in enumerate(raw):
        text: str | None = None
        key: str | None = None
        if isinstance(item, str):
            text = item
        elif isinstance(item, dict):
            candidate = item.get("text")
            if isinstance(candidate, str):
                text = candidate
            if "source" in item and "source_id" in item:
                key = _identity_key(item["source"], item["source_id"])
        if text is None:
            raise ValueError("negatives must be documents")
        if not text.strip():
            raise ValueError("negative documents must not be empty")
        if key is None:
            key = _negative_document_key(
                row.get("source", "unknown"), row.get("source_id", "unknown"), index
            )
        references.append((text, key))
    return tuple(references)


def read_negative_texts(row: dict[str, Any]) -> tuple[str, ...]:
    """Read the optional per-record negatives as document texts."""
    return tuple(text for text, _ in read_negative_references(row))


def _negative_document_key(source: object, source_id: object, index: int) -> str:
    """Namespace a negative document so it can never match a positive key.

    Document keys are two-element lists, so a four-element negative key can
    never collide with one.
    """
    return json.dumps(
        ["negative", str(source), str(source_id), index],
        ensure_ascii=False,
        separators=(",", ":"),
    )


def _load_pairs(path: Path, max_negatives: int = 0) -> list[PairRecord]:
    pairs = []
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            query_key = _identity_key(row["source"], _query_identifier(row))
            document_key = _identity_key(row["source"], row["source_id"])
            negatives = read_negative_references(row)
            if max_negatives:
                negatives = negatives[:max_negatives]
            pairs.append((row["query"], row["positive"], query_key, document_key, negatives))
    if not pairs:
        raise ValueError("training pair file is empty")
    return pairs


def _relevance_by_query(
    pairs: Sequence[Sequence[Any]],
) -> dict[str, set[str]]:
    """Collect the known relevance edges; records may carry extra fields."""
    relevance: dict[str, set[str]] = {}
    for pair in pairs:
        query_key, document_key = pair[2], pair[3]
        relevance.setdefault(query_key, set()).add(document_key)
    return relevance


def _positive_mask(
    query_keys: list[str],
    document_keys: list[str],
    *,
    device,
    relevance_by_query: dict[str, set[str]] | None = None,
):
    """Build known edge labels; shared nodes do not imply transitive relevance."""
    import torch

    # The matrix is rectangular once mined negatives are appended as extra
    # document columns, so the two key lists are not required to be the same
    # length. Only the fallback that infers relevance from position needs the
    # square shape, and that fallback is used only when no relevance is given.
    if relevance_by_query is None:
        if len(query_keys) != len(document_keys):
            raise ValueError(
                "query and document key counts must match when relevance is inferred from position"
            )
        relevance_by_query = {}
        for query_key, document_key in zip(query_keys, document_keys, strict=True):
            relevance_by_query.setdefault(query_key, set()).add(document_key)

    document_positions: dict[str, list[int]] = {}
    for index, document_key in enumerate(document_keys):
        document_positions.setdefault(document_key, []).append(index)
    row_indices: list[int] = []
    column_indices: list[int] = []
    for row_index, query_key in enumerate(query_keys):
        relevant_documents = relevance_by_query.get(query_key, set())
        for document_key, column_indices_for_key in document_positions.items():
            if document_key not in relevant_documents:
                continue
            for column_index in column_indices_for_key:
                row_indices.append(row_index)
                column_indices.append(column_index)

    positive_mask = torch.zeros(
        (len(query_keys), len(document_keys)), dtype=torch.bool, device=device
    )
    if row_indices:
        coordinates = torch.tensor([row_indices, column_indices], dtype=torch.int64, device=device)
        positive_mask[coordinates[0], coordinates[1]] = True
    return positive_mask


def _multi_positive_loss(
    scores,
    query_keys: list[str],
    document_keys: list[str],
    relevance_by_query: dict[str, set[str]] | None = None,
):
    """InfoNCE that preserves known many-to-many query/document relevance.

    The score matrix may be rectangular: extra document columns (hard
    negatives) join the denominator of the query-to-document direction, while
    the document-to-query direction keeps the positive-only sub-matrix, so the
    original square objective is untouched when no negatives are present.
    """
    import torch

    if scores.ndim != 2 or scores.shape != (len(query_keys), len(document_keys)):
        raise ValueError("scores must have one row per query and one column per document")
    positive_mask = _positive_mask(
        query_keys,
        document_keys,
        device=scores.device,
        relevance_by_query=relevance_by_query,
    )

    def direction(logits, mask):
        log_probabilities = torch.nn.functional.log_softmax(logits, dim=1)
        positive_log_probability = torch.logsumexp(
            log_probabilities.masked_fill(~mask, float("-inf")), dim=1
        )
        return -positive_log_probability.mean()

    documents_with_positives = positive_mask.any(dim=0)
    if bool(documents_with_positives.all()):
        return (direction(scores, positive_mask) + direction(scores.T, positive_mask.T)) / 2
    positive_scores = scores[:, documents_with_positives]
    positive_only_mask = positive_mask[:, documents_with_positives]
    return (
        direction(scores, positive_mask) + direction(positive_scores.T, positive_only_mask.T)
    ) / 2


def _collate_pairs(rows: list[PairRecord]) -> list[PairRecord]:
    """Keep the batch rows intact so ragged negative lists are not truncated."""
    return list(rows)


def _as_backend_array(values: Sequence[float], reference: Any) -> Any:
    """Return ``values`` in the same backend as ``reference``."""
    if hasattr(reference, "detach"):
        import torch

        return torch.tensor(list(values), dtype=reference.dtype, device=reference.device)
    return np.asarray(values, dtype=float)


def _log_softmax(row: Any) -> Any:
    """Log-softmax of one row of scores."""
    shifted = row - backend_max(row)
    return shifted - backend_log(backend_sum(backend_exp(shifted)))


def _teacher_kl_divergence(
    student_rows: Sequence[Any],
    teacher_rows: Sequence[Sequence[float]],
    teacher_temperature: float = 1.0,
) -> Any:
    """KL(teacher || student) averaged over the query rows of the batch."""
    if len(student_rows) != len(teacher_rows):
        raise ValueError("student and teacher rows must have the same length")
    if not student_rows:
        raise ValueError("the teacher divergence needs at least one query row")
    total: Any = None
    for student_row, teacher_row in zip(student_rows, teacher_rows, strict=True):
        teacher_values = _as_backend_array(teacher_row, student_row)
        teacher_log_probabilities = _log_softmax(teacher_values / teacher_temperature)
        student_log_probabilities = _log_softmax(student_row)
        probabilities = backend_exp(teacher_log_probabilities)
        row_divergence = backend_sum(
            probabilities * (teacher_log_probabilities - student_log_probabilities)
        )
        total = row_divergence if total is None else total + row_divergence
    return total / len(student_rows)


def _distillation_loss(
    base_loss: Any,
    student_rows: Sequence[Any],
    teacher_rows: Sequence[Sequence[float]],
    *,
    teacher_kl_weight: float,
    teacher_temperature: float = 1.0,
) -> Any:
    """Add the optional teacher KL term to the embed objective.

    A zero weight returns the base objective untouched, so the embed path keeps
    its original behaviour while distillation is switched off.
    """
    if teacher_kl_weight <= 0:
        return base_loss
    divergence = _teacher_kl_divergence(student_rows, teacher_rows, teacher_temperature)
    return base_loss + teacher_kl_weight * divergence


def _teacher_candidate_rows(
    teacher: Any,
    queries: list[str],
    positives: list[str],
    negatives_by_row: list[list[str]],
    scores: Any,
    batch_size: int,
) -> tuple[list[Any], list[list[float]]]:
    """Collect the student and teacher distributions over each query's candidates.

    Both distributions must share a support, so every query contributes its own
    positive plus the negatives attached to it, never the whole in-batch matrix.
    """
    student_rows: list[Any] = []
    teacher_rows: list[list[float]] = []
    offset = batch_size
    for index, query in enumerate(queries):
        negatives = negatives_by_row[index]
        columns = [index, *range(offset, offset + len(negatives))]
        offset += len(negatives)
        pairs = [(query, positives[index])]
        pairs.extend((query, negative) for negative in negatives)
        teacher_rows.append([float(score) for score in teacher(pairs)])
        student_rows.append(scores[index, columns])
    return student_rows, teacher_rows


def _teacher_scorer(config: TrainConfig, device: str) -> Any:
    """Build the teacher callable used by the distillation term."""
    if not config.teacher_model_id:
        raise ValueError("teacher_kl_weight requires teacher_model_id to name the teacher")
    from .reranker import Qwen3RerankerScorer

    return Qwen3RerankerScorer(
        config.teacher_model_id,
        revision=config.teacher_model_revision or "main",
        device=device,
    )


def save_training_state(
    directory: Path,
    *,
    step: int,
    batches_seen: int,
    optimizer: Any,
    scheduler: Any,
    scaler: Any,
    overflow_count: int,
    elapsed_seconds: float,
) -> dict[str, Any]:
    """Write what a resumed run needs beside the saved encoder.

    Two files, because they differ by orders of magnitude in size.
    ``training-position.json`` is a few hundred bytes: the step, the batch
    position and whether optimizer state was saved. ``training-state.pt`` holds
    the optimizer, scheduler, scaler and RNG state; for full AdamW on a 1.7B
    model that is about 13.6 GB, for 8-bit AdamW about a quarter of that.

    The optimizer state is omitted when it cannot be serialized, and the
    position file says so, so a resumed run with fresh moments is visible in
    its receipt instead of silent.
    """
    import torch

    position: dict[str, Any] = {
        "step": step,
        "batches_seen": batches_seen,
        "overflow_count": overflow_count,
        "elapsed_seconds": elapsed_seconds,
        "optimizer_state_saved": False,
    }
    state: dict[str, Any] = {
        "scheduler": scheduler.state_dict(),
        "scaler": scaler.state_dict(),
        "torch_rng_state": torch.get_rng_state(),
        "optimizer": None,
    }
    if torch.cuda.is_available():
        state["cuda_rng_state"] = torch.cuda.get_rng_state_all()
    try:
        state["optimizer"] = optimizer.state_dict()
        torch.save(state, directory / TRAINING_STATE_NAME)
        position["optimizer_state_saved"] = True
    except Exception as exc:  # noqa: BLE001 - any serialization failure means the same thing
        state["optimizer"] = None
        torch.save(state, directory / TRAINING_STATE_NAME)
        print(
            json.dumps(
                {
                    "event": "optimizer_state_not_serializable",
                    "error": f"{type(exc).__name__}: {exc}"[:300],
                }
            ),
            flush=True,
        )
    (directory / TRAINING_POSITION_NAME).write_text(json.dumps(position, indent=2) + "\n")
    return position


def load_training_position(directory: Path) -> dict[str, Any]:
    """Read the small position file of a checkpoint."""
    return json.loads((directory / TRAINING_POSITION_NAME).read_text())


def load_training_state(directory: Path) -> dict[str, Any] | None:
    """Read the large state file of a checkpoint, or None when it is absent."""
    state_file = directory / TRAINING_STATE_NAME
    if not state_file.is_file():
        return None
    import torch

    return torch.load(state_file, map_location="cpu", weights_only=False)


def build_optimizer(
    config: TrainConfig,
    parameters: Any,
    *,
    fused_allowed: bool,
) -> Any:
    """Build the optimizer named by ``config.optimizer``.

    ``adamw`` is the torch AdamW the trainer has always used, with the fused
    kernel selected on NVIDIA hardware.  ``adamw8bit`` keeps the same update
    rule but stores the first and second moments as 8-bit blocks, which is
    what lets a 1.7B full fine-tune fit a 16 GB card: every optimizer moment
    costs one byte per parameter instead of four.
    """
    if config.optimizer == OPTIMIZER_ADAMW8BIT:
        return _build_adamw8bit_optimizer(config, parameters)
    if config.optimizer == OPTIMIZER_ADAMW:
        return _build_torch_adamw_optimizer(config, parameters, fused_allowed=fused_allowed)
    raise ValueError(
        f"unknown optimizer {config.optimizer!r}; "
        f"supported optimizers: {', '.join(SUPPORTED_OPTIMIZERS)}"
    )


def _build_torch_adamw_optimizer(
    config: TrainConfig,
    parameters: Any,
    *,
    fused_allowed: bool,
) -> Any:
    """Build the torch AdamW optimizer, fused where the accelerator allows it."""
    from torch.optim import AdamW

    return AdamW(
        parameters,
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
        fused=fused_allowed,
    )


def _build_adamw8bit_optimizer(config: TrainConfig, parameters: Any) -> Any:
    """Build the bitsandbytes 8-bit AdamW optimizer.

    The update rule matches torch AdamW and only the stored moments are
    quantized.  bitsandbytes has no fused kernel, so no ``fused`` flag is
    passed.
    """
    try:
        from bitsandbytes import optim as bnb_optim  # ty: ignore[unresolved-import]
    except ImportError as exc:
        raise ImportError(
            "the adamw8bit optimizer needs the bitsandbytes package on the training host"
        ) from exc

    return bnb_optim.AdamW8bit(
        parameters,
        lr=config.learning_rate,
        betas=(0.9, 0.999),
        eps=1e-8,
        weight_decay=config.weight_decay,
    )


def train(
    pairs_path: Path,
    output_dir: Path,
    config_path: Path,
    device: str = "auto",
    tracking: TrackingConfig | None = None,
    validation_pairs_path: Path | None = None,
) -> dict[str, Any]:
    import torch
    from torch.utils.data import DataLoader
    from transformers import get_linear_schedule_with_warmup

    config = TrainConfig.load(config_path)
    if config.model_type not in {"embed", "rerank"}:
        raise ValueError(f"unknown model_type {config.model_type!r}; expected embed or rerank")
    if config.model_type == "rerank":
        # The rerank mode owns its own loop and receipt; it does not yet track
        # to W&B or run the embedding validation split.
        from .reranker import train_reranker

        return train_reranker(pairs_path, output_dir, config, device)
    tracking = tracking or TrackingConfig()
    random.seed(config.seed)
    np.random.seed(config.seed)
    torch.manual_seed(config.seed)
    pairs = _load_pairs(pairs_path, config.max_negatives)
    relevance_by_query = _relevance_by_query(pairs)

    def _epoch_loader(epoch: int) -> Any:
        # The order of an epoch depends only on (seed, epoch), not on how much
        # the global generator was consumed before, so a resumed run skips
        # forward to the batch an uninterrupted run would have seen next.
        generator = torch.Generator()
        generator.manual_seed(config.seed * 1000003 + epoch)
        return DataLoader(
            cast(Any, pairs),
            batch_size=config.batch_size,
            shuffle=True,
            collate_fn=_collate_pairs,
            generator=generator,
        )

    resume_dir = Path(config.resume_from) if config.resume_from else None
    if resume_dir is not None and not (resume_dir / TRAINING_POSITION_NAME).is_file():
        raise FileNotFoundError(
            f"{resume_dir} has no {TRAINING_POSITION_NAME}; it is not a resumable checkpoint"
        )
    # The packaged base model and every saved checkpoint are bf16, and the
    # encoder loads them in their native dtype, so an fp16 run has to load the
    # weights in fp16: bf16 gradients cannot be unscaled by the fp16
    # GradScaler. The other precisions keep the checkpoint's native dtype.
    resolved_device = resolve_device(device)
    device_type = resolved_device.partition(":")[0]
    load_dtype = resolve_load_dtype(config, device_type, torch)
    encoder = EmbeddingEncoder(
        # A resumed run continues from the saved weights, not the base model.
        str(resume_dir) if resume_dir is not None else config.model_id,
        "main" if resume_dir is not None else config.model_revision,
        resolved_device,
        load_dtype=load_dtype,
    )
    autocast_precisions = {"fp16", "bf16", "bf16_mixed"}
    if config.precision in autocast_precisions | {"fp8"} and encoder.device_type != "cuda":
        raise ValueError("fp16, bf16, bf16_mixed and fp8 training require a CUDA or ROCm device")
    if config.precision in {"bf16", "bf16_mixed"}:
        with torch.cuda.device(encoder.device):
            bf16_supported = torch.cuda.is_bf16_supported()
        if not bf16_supported:
            raise ValueError("bf16 is not supported by this device; use fp16 or fp32")
    if config.precision == "fp8":
        converted = convert_to_float8(encoder.model)
        print(json.dumps({"fp8_linear_layers_converted": converted}), flush=True)
    # A checkpoint that is not fp16 produces gradients the fp16 GradScaler
    # cannot unscale, so name the dtype and the fix here instead of letting
    # torch fail inside the optimizer step.
    enforce_precision_dtypes(config, encoder.model.parameters(), expected_dtype=torch.float16)
    lora_parameters: dict[str, Any] = {}
    if config.lora_r:
        lora_trainable, lora_total = encoder.attach_lora(
            config.lora_r, config.lora_alpha, config.lora_dropout
        )
        lora_parameters = {
            "lora_r": config.lora_r,
            "lora_alpha": config.lora_alpha,
            "lora_trainable_parameters": lora_trainable,
            "lora_total_parameters": lora_total,
        }
    frozen = apply_trainable_modules(encoder.model, config.train_modules)
    trainable = [parameter for parameter in encoder.model.parameters() if parameter.requires_grad]
    print(
        json.dumps(
            {
                "train_modules": config.train_modules,
                "frozen_parameters": frozen,
                "trainable_parameters": sum(parameter.numel() for parameter in trainable),
                "max_negatives": config.max_negatives,
                "pairs_negatives": sorted({len(record[4]) for record in pairs})[:8],
                **lora_parameters,
            }
        ),
        flush=True,
    )
    if encoder.device_type == "cuda":
        torch.set_float32_matmul_precision("high")
        torch.cuda.reset_peak_memory_stats(encoder.device)
    encoder.model.train()
    if config.gradient_checkpointing:
        # Trading compute for memory: a 24 GB card cannot hold a 1.7B full
        # fine-tune with AdamW at a useful batch size without it, and batch 1 is
        # not a fallback because in-batch negatives disappear and the gradient is
        # exactly zero.
        for module in encoder.model.modules():
            enable = getattr(module, "gradient_checkpointing_enable", None)
            if enable is not None:
                enable()
                break
    teacher = None
    if config.teacher_kl_weight > 0:
        teacher = _teacher_scorer(config, device)
    # Fused AdamW is a useful NVIDIA default, but its support varies across
    # ROCm device families and PyTorch builds. Prefer the portable implementation
    # until the exact AMD target has been probed.
    fused_optimizer = encoder.accelerator == "cuda"
    optimizer = build_optimizer(
        config,
        trainable,
        fused_allowed=fused_optimizer,
    )
    scaler = torch.amp.GradScaler(
        "cuda",
        enabled=config.precision == "fp16",
        init_scale=config.fp16_initial_scale,
    )
    amp_dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
    batches_per_epoch = math.ceil(len(pairs) / config.batch_size)
    epochs_steps = math.ceil(batches_per_epoch / config.gradient_accumulation_steps)
    available_steps = epochs_steps * config.epochs
    update_steps = min(available_steps, config.max_steps or available_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(update_steps * config.warmup_ratio), update_steps
    )
    optimizer.zero_grad(set_to_none=True)
    step = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    started_clock = time.monotonic()
    run: Any = None
    if tracking.mode != "disabled":
        try:
            import wandb
        except ImportError as exc:
            raise RuntimeError("install the train extra to enable W&B tracking") from exc
        wandb_directory = output_dir / "wandb"
        wandb_directory.mkdir(parents=True, exist_ok=True)
        run = wandb.init(
            project=tracking.project,
            entity=tracking.entity,
            name=tracking.run_name,
            group=tracking.group,
            mode=tracking.mode,
            dir=str(wandb_directory),
            config={
                **asdict(config),
                "pairs": len(pairs),
                "pairs_sha256": _sha256(pairs_path),
                "model_revision": config.model_revision,
                "device": encoder.device,
                "accelerator": encoder.accelerator,
                "fused_optimizer": fused_optimizer,
            },
            tags=["embedding-training", "lfm2.5-embedding", "contrastive"],
            job_type="train",
        )
    accumulated_loss = 0.0
    overflow_count = 0
    step = 0
    batches_seen = 0
    start_step = 0
    resume_batches_seen = 0
    optimizer_state_restored = False
    scheduler_restored = False
    stopped_early = False
    last_checkpoint_step = 0
    if resume_dir is not None:
        position = load_training_position(resume_dir)
        start_step = int(position["step"])
        resume_batches_seen = int(position.get("batches_seen", 0))
        overflow_count = int(position.get("overflow_count", 0))
        state = load_training_state(resume_dir)
        if state is not None:
            if state.get("optimizer"):
                optimizer.load_state_dict(state["optimizer"])
                optimizer_state_restored = True
            scheduler.load_state_dict(state["scheduler"])
            scheduler_restored = True
            scaler.load_state_dict(state["scaler"])
            if state.get("torch_rng_state") is not None:
                torch.set_rng_state(state["torch_rng_state"])
            if state.get("cuda_rng_state") is not None and encoder.device_type == "cuda":
                # Saved RNG states are CPU byte tensors and must stay that way.
                torch.cuda.set_rng_state_all(state["cuda_rng_state"])
        else:
            # Weights and position only (the state file was too large to keep):
            # the learning-rate schedule is fast-forwarded to the same step,
            # and the optimizer starts with fresh moments, which the receipt
            # records.
            for _ in range(start_step):
                scheduler.step()
        step = start_step
        print(
            json.dumps(
                {
                    "event": "resumed",
                    "from_step": start_step,
                    "batches_seen": resume_batches_seen,
                    "optimizer_state_restored": optimizer_state_restored,
                    "scheduler_restored": scheduler_restored,
                }
            ),
            flush=True,
        )
    validation_metrics: dict[str, float] = {}
    validation_history: list[dict[str, float]] = []
    checkpoint_dir: Path | None = None
    try:
        for epoch in range(config.epochs):
            if step >= update_steps:
                break
            loader = _epoch_loader(epoch)
            for batch_index, batch in enumerate(loader, 1):
                if batches_seen < resume_batches_seen:
                    # An earlier run already trained on this batch; skip it.
                    batches_seen += 1
                    continue
                batches_seen += 1
                queries = [row[0] for row in batch]
                positives = [row[1] for row in batch]
                query_keys = [row[2] for row in batch]
                document_keys = [row[3] for row in batch]
                batch_negatives = [row[4] for row in batch]
                negative_texts = [text for row in batch_negatives for text, _ in row]
                negative_keys = [key for row in batch_negatives for _, key in row]
                with torch.autocast(
                    device_type=encoder.device_type,
                    dtype=amp_dtype,
                    enabled=config.precision in autocast_precisions,
                ):
                    query_embeddings = encoder.encode_torch(
                        queries, config.max_length, prompt_name="query"
                    )
                    positive_embeddings = encoder.encode_torch(
                        positives, config.max_length, prompt_name="document"
                    )
                    if negative_texts:
                        negative_embeddings = encoder.encode_torch(
                            negative_texts, config.max_length, prompt_name="document"
                        )
                        document_embeddings = torch.cat(
                            [positive_embeddings, negative_embeddings], dim=0
                        )
                    else:
                        document_embeddings = positive_embeddings
                    scores = query_embeddings @ document_embeddings.T / config.temperature
                    raw_loss = _multi_positive_loss(
                        scores, query_keys, document_keys + negative_keys, relevance_by_query
                    )
                if teacher is not None:
                    student_rows, teacher_rows = _teacher_candidate_rows(
                        teacher,
                        queries,
                        positives,
                        [texts for texts, _ in batch_negatives],
                        scores,
                        len(queries),
                    )
                    raw_loss = _distillation_loss(
                        raw_loss,
                        student_rows,
                        teacher_rows,
                        teacher_kl_weight=config.teacher_kl_weight,
                        teacher_temperature=config.teacher_temperature,
                    )
                accumulated_loss += float(raw_loss.detach().cpu())
                loss = raw_loss / config.gradient_accumulation_steps
                scaler.scale(loss).backward()
                should_update = (
                    batch_index % config.gradient_accumulation_steps == 0
                    or batch_index == len(loader)
                )
                if not should_update:
                    continue
                scaler.unscale_(optimizer)
                gradient_norm = torch.nn.utils.clip_grad_norm_(encoder.model.parameters(), 1.0)
                scale_before_step = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if scaler.is_enabled() and scaler.get_scale() < scale_before_step:
                    overflow_count += 1
                    accumulated_loss = 0.0
                    optimizer.zero_grad(set_to_none=True)
                    print(
                        json.dumps(
                            {
                                "event": "fp16_overflow",
                                "epoch": epoch + 1,
                                "batch": batch_index,
                                "gradient_norm": float(gradient_norm.detach().cpu()),
                                "previous_scale": scale_before_step,
                                "new_scale": scaler.get_scale(),
                            }
                        ),
                        flush=True,
                    )
                    continue
                if not torch.isfinite(gradient_norm):
                    raise FloatingPointError("non-finite gradient norm")
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                step += 1
                elapsed = time.monotonic() - started_clock
                metrics = {
                    "train/loss": accumulated_loss / config.gradient_accumulation_steps,
                    "train/learning_rate": scheduler.get_last_lr()[0],
                    "train/gradient_norm": float(gradient_norm.detach().cpu()),
                    "train/epoch": epoch + batch_index / len(loader),
                    "train/examples_seen": step
                    * config.batch_size
                    * config.gradient_accumulation_steps,
                    "train/steps_per_second": step / elapsed,
                }
                accumulated_loss = 0.0
                if run is not None:
                    run.log(metrics, step=step)
                if step == 1 or step % config.log_every_steps == 0 or step == update_steps:
                    progress = {
                        "started_at": started_at.isoformat(),
                        "updated_at": datetime.now(UTC).isoformat(),
                        "step": step,
                        "total_steps": update_steps,
                        "wandb_mode": tracking.mode,
                        **metrics,
                    }
                    _write_progress(output_dir / "training_progress.json", progress)
                    print(json.dumps(progress), flush=True)
                if (
                    _due(step, config.validate_every_steps, update_steps)
                    and validation_pairs_path is not None
                ):
                    from .evaluation import evaluate

                    periodic = evaluate(encoder, validation_pairs_path)
                    # encode() leaves the model in eval mode; put it back so
                    # the rest of the run trains with dropout and checkpointing.
                    encoder.model.train()
                    entry = {"step": float(step), **periodic}
                    validation_history.append(entry)
                    print(json.dumps({"validation_at_step": step, **periodic}), flush=True)
                stopping = (
                    config.stop_after_steps > 0 and step - start_step >= config.stop_after_steps
                )
                if _due(step, config.checkpoint_every_steps, update_steps) or stopping:
                    checkpoint_dir = output_dir.with_name(output_dir.name + "-checkpoint")
                    encoder.save(checkpoint_dir)
                    last_checkpoint_step = step
                    save_training_state(
                        checkpoint_dir,
                        step=step,
                        batches_seen=batches_seen,
                        optimizer=optimizer,
                        scheduler=scheduler,
                        scaler=scaler,
                        overflow_count=overflow_count,
                        elapsed_seconds=time.monotonic() - started_clock,
                    )
                    print(
                        json.dumps(
                            {"checkpoint_step": step, "checkpoint_dir": str(checkpoint_dir)}
                        ),
                        flush=True,
                    )
                if stopping:
                    stopped_early = True
                    break
                if step >= update_steps:
                    break
            if stopped_early or step >= update_steps:
                break
        # A run can end without its cadence firing (a short epoch). When the
        # run is chunked it still leaves a checkpoint at its last step, or the
        # next chunk would restart from an older position.
        chunked = config.stop_after_steps > 0 or config.resume_from is not None
        if chunked and step != last_checkpoint_step:
            checkpoint_dir = output_dir.with_name(output_dir.name + "-checkpoint")
            encoder.save(checkpoint_dir)
            save_training_state(
                checkpoint_dir,
                step=step,
                batches_seen=batches_seen,
                optimizer=optimizer,
                scheduler=scheduler,
                scaler=scaler,
                overflow_count=overflow_count,
                elapsed_seconds=time.monotonic() - started_clock,
            )
            print(
                json.dumps(
                    {"checkpoint_step": step, "checkpoint_dir": str(checkpoint_dir), "final": True}
                ),
                flush=True,
            )
        if step == 0:
            raise RuntimeError("training completed without a successful optimizer step")
        # A run stopped for a later chunk validates once, when it is finished.
        if validation_pairs_path is not None and not stopped_early:
            from .evaluation import evaluate

            validation_metrics = {
                f"validation/{name}": value
                for name, value in evaluate(encoder, validation_pairs_path).items()
            }
            if run is not None:
                run.log(validation_metrics, step=step)
                for name, value in validation_metrics.items():
                    run.summary[name] = value
            print(json.dumps(validation_metrics), flush=True)
    finally:
        if run is not None:
            run.finish()
    if config.lora_r:
        encoder.merge_lora()
    encoder.save(output_dir)
    finished_at = datetime.now(UTC)
    receipt = {
        "config": asdict(config),
        "pairs": len(pairs),
        "pairs_sha256": _sha256(pairs_path),
        "optimizer_steps": step,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": time.monotonic() - started_clock,
        "device": encoder.device,
        "accelerator": encoder.accelerator,
        "torch_version": torch.__version__,
        "hip_version": torch.version.hip,
        "cuda_version": torch.version.cuda,
        "optimizer": config.optimizer,
        "fused_optimizer": fused_optimizer,
        "fp16_overflow_count": overflow_count,
        "resumed_from": str(resume_dir) if resume_dir is not None else None,
        "resumed_from_step": start_step,
        "optimizer_state_restored": optimizer_state_restored,
        "scheduler_restored": scheduler_restored,
        "stopped_early": stopped_early,
        "stop_after_steps": config.stop_after_steps,
        "batches_seen": batches_seen,
        "pooling": encoder.pooling_mode,
        "prompts": {
            "query": encoder.model.prompts["query"],
            "document": encoder.model.prompts["document"],
        },
        "accelerator_name": (
            torch.cuda.get_device_name(encoder.device)
            if encoder.device_type == "cuda"
            else encoder.device
        ),
        "peak_memory_allocated_bytes": (
            torch.cuda.max_memory_allocated(encoder.device)
            if encoder.device_type == "cuda"
            else None
        ),
        "peak_memory_reserved_bytes": (
            torch.cuda.max_memory_reserved(encoder.device)
            if encoder.device_type == "cuda"
            else None
        ),
        "tracking": asdict(tracking),
        "wandb_run_id": getattr(run, "id", None),
        "wandb_run_url": getattr(run, "url", None),
        "validation": validation_metrics,
        "validation_history": validation_history,
        "rolling_checkpoint_dir": str(checkpoint_dir) if checkpoint_dir else None,
    }
    (output_dir / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt

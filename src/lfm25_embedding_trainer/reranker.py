"""Pointwise reranker training mode built on the same base checkpoint.

The checkpoint that produces embeddings can also be trained as a yes/no-logit
cross-encoder: every (query, document) pair is scored with the softmax over
the "yes" and "no" token logits, and the model is trained pointwise on
(query, positive, negatives) triples.  The scoring and loss helpers are pure
functions that accept numpy arrays and torch tensors alike, so they can be
unit tested with synthetic logits without loading a model.
"""

from __future__ import annotations

import json
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from .training import (
    TrainConfig,
    _sha256,
    backend_exp,
    backend_mean,
    backend_softplus,
    read_negative_texts,
)

TRUE_TOKEN_ID = 9693
FALSE_TOKEN_ID = 2152
DEFAULT_INSTRUCTION = "Given a web search query, retrieve relevant passages that answer the query."


def format_rerank_input(instruction: str, query: str, document: str) -> str:
    """Format one rerank pair as instruction, query, and document."""
    return f"<Instruction>: {instruction}\n<Query>: {query}\n<Document>: {document}"


@dataclass(frozen=True, slots=True)
class RerankTriple:
    """One pointwise training example: a query, its positive, and its negatives."""

    query: str
    positive: str
    negatives: tuple[str, ...]


def build_rerank_triples(
    rows: Sequence[dict[str, Any]],
    *,
    max_negatives: int | None = None,
) -> list[RerankTriple]:
    """Build the pointwise triples used by the rerank mode.

    The negatives come from the optional ``negatives`` field of the pair
    records; a record without negatives yields a triple with no candidate
    beyond its positive.
    """
    triples: list[RerankTriple] = []
    for row in rows:
        query = row.get("query")
        positive = row.get("positive")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("every pair needs a non-empty query")
        if not isinstance(positive, str) or not positive.strip():
            raise ValueError("every pair needs a non-empty positive document")
        negatives = read_negative_texts(row)
        if max_negatives is not None:
            negatives = negatives[:max_negatives]
        triples.append(RerankTriple(query=query, positive=positive, negatives=negatives))
    return triples


def yes_no_probability(true_logits: Any, false_logits: Any) -> Any:
    """Score a pair with the softmax over the yes and no token logits.

    ``softmax([true, false])[0]`` is the logistic function of the logit gap,
    which is the score the reranker head is trained on.
    """
    return 1.0 / (1.0 + backend_exp(-(true_logits - false_logits)))


def pointwise_pair_loss(true_logits: Any, false_logits: Any, labels: Any) -> Any:
    """Mean binary cross-entropy for labeled pairs (1 = relevant, 0 = not).

    The loss is the cross-entropy of the two-way softmax: a relevant pair pays
    ``-log p(yes)`` and a rejected pair pays ``-log p(no)``.
    """
    yes_loss = backend_softplus(false_logits - true_logits)
    no_loss = backend_softplus(true_logits - false_logits)
    return backend_mean(labels * yes_loss + (1 - labels) * no_loss)


def pointwise_triple_loss(
    positive_true_logit: Any,
    positive_false_logit: Any,
    negative_true_logits: Any,
    negative_false_logits: Any,
) -> Any:
    """Pointwise loss for one (query, positive, negatives) triple.

    The positive is labelled relevant and every negative is labelled
    irrelevant; the two halves are averaged so a triple with many negatives
    does not drown out its positive.
    """
    if len(negative_true_logits) == 0:
        raise ValueError("a rerank triple needs at least one negative")
    positive_loss = pointwise_pair_loss(positive_true_logit, positive_false_logit, 1.0)
    negative_loss = pointwise_pair_loss(negative_true_logits, negative_false_logits, 0.0)
    return (positive_loss + negative_loss) / 2


class Qwen3RerankerScorer:
    """Score (query, document) pairs with a yes/no-logit cross-encoder.

    The score of a pair is the softmax over the "yes" and "no" token logits at
    the final position of the formatted input, which is the Qwen3-Reranker
    convention.  The scorer doubles as the teacher of the embed objective.
    """

    def __init__(
        self,
        model_id: str,
        revision: str = "main",
        device: str = "auto",
        *,
        max_length: int = 1024,
        batch_size: int = 8,
        instruction: str = DEFAULT_INSTRUCTION,
        true_token_id: int = TRUE_TOKEN_ID,
        false_token_id: int = FALSE_TOKEN_ID,
        dtype: str = "bfloat16",
    ) -> None:
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        from .modeling import resolve_device

        self.torch = torch
        self.true_token_id = true_token_id
        self.false_token_id = false_token_id
        self.instruction = instruction
        self.max_length = max_length
        self.batch_size = batch_size
        self.device = resolve_device(device)
        self.tokenizer = AutoTokenizer.from_pretrained(
            model_id, revision=revision, trust_remote_code=True
        )
        self.model = AutoModelForCausalLM.from_pretrained(
            model_id,
            revision=revision,
            trust_remote_code=True,
            dtype=getattr(torch, dtype),
        )
        self.model.to(self.device)
        self.model.eval()

    def format(self, query: str, document: str) -> str:
        """Format one pair with the configured instruction."""
        return format_rerank_input(self.instruction, query, document)

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Return one relevance score per (query, document) pair."""
        torch = self.torch
        scores: list[float] = []
        for start in range(0, len(pairs), self.batch_size):
            chunk = list(pairs[start : start + self.batch_size])
            texts = [self.format(query, document) for query, document in chunk]
            encoded = self.tokenizer(
                texts,
                return_tensors="pt",
                padding=True,
                truncation=True,
                max_length=self.max_length,
            )
            encoded = {key: value.to(self.device) for key, value in encoded.items()}
            with torch.no_grad():
                logits = self.model(**encoded).logits
            last_positions = encoded["attention_mask"].sum(dim=1) - 1
            rows = torch.arange(logits.size(0), device=logits.device)
            true_logits = logits[rows, last_positions, self.true_token_id]
            false_logits = logits[rows, last_positions, self.false_token_id]
            probabilities = yes_no_probability(true_logits, false_logits)
            scores.extend(float(value) for value in probabilities.detach().cpu().tolist())
        return scores

    def __call__(self, pairs: Sequence[tuple[str, str]]) -> list[float]:
        """Score pairs; the scorer is the teacher callable of the embed path."""
        return self.score_pairs(pairs)


def _batches(triples: Sequence[RerankTriple], batch_size: int) -> list[list[RerankTriple]]:
    """Split the triples into deterministic batches."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    return [
        list(triples[start : start + batch_size]) for start in range(0, len(triples), batch_size)
    ]


def _candidate_texts(
    batch: Sequence[RerankTriple], instruction: str
) -> tuple[list[str], list[int]]:
    """Format the candidates of every triple in the batch.

    A triple without its own negatives falls back to the other positives of
    the batch, so every triple is trained against at least one rejection.
    """
    positives = [triple.positive for triple in batch]
    texts: list[str] = []
    counts: list[int] = []
    for index, triple in enumerate(batch):
        negatives = list(triple.negatives)
        if not negatives:
            negatives = [text for other, text in enumerate(positives) if other != index]
        if not negatives:
            raise ValueError("a rerank triple needs at least one negative candidate")
        texts.append(format_rerank_input(instruction, triple.query, triple.positive))
        texts.extend(
            format_rerank_input(instruction, triple.query, negative) for negative in negatives
        )
        counts.append(1 + len(negatives))
    return texts, counts


def _candidate_logits(
    model: Any,
    tokenizer: Any,
    texts: Sequence[str],
    config: TrainConfig,
    device: str,
) -> tuple[Any, Any]:
    """Return the yes and no token logits of every candidate at its last position."""
    import torch

    true_chunks: list[Any] = []
    false_chunks: list[Any] = []
    for start in range(0, len(texts), config.batch_size):
        chunk = list(texts[start : start + config.batch_size])
        encoded = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=config.max_length,
        )
        encoded = {key: value.to(device) for key, value in encoded.items()}
        logits = model(**encoded).logits
        last_positions = encoded["attention_mask"].sum(dim=1) - 1
        rows = torch.arange(logits.size(0), device=logits.device)
        true_chunks.append(logits[rows, last_positions, TRUE_TOKEN_ID])
        false_chunks.append(logits[rows, last_positions, FALSE_TOKEN_ID])
    return torch.cat(true_chunks), torch.cat(false_chunks)


def train_reranker(
    pairs_path: Path,
    output_dir: Path,
    config: TrainConfig,
    device: str = "auto",
) -> dict[str, Any]:
    """Train the base checkpoint as a yes/no-logit cross-encoder reranker.

    The model is trained pointwise: every triple contributes its positive as a
    relevant pair and its negatives as rejected pairs.
    """
    import torch
    from torch.optim import AdamW
    from transformers import (
        AutoModelForCausalLM,
        AutoTokenizer,
        get_linear_schedule_with_warmup,
    )

    from .data import read_jsonl
    from .modeling import resolve_device

    if config.model_type != "rerank":
        raise ValueError(f"model_type must be rerank, not {config.model_type!r}")
    rows = list(read_jsonl(pairs_path))
    if not rows:
        raise ValueError("training pair file is empty")
    instruction = config.rerank_instruction or DEFAULT_INSTRUCTION
    triples = build_rerank_triples(rows, max_negatives=config.rerank_max_negatives)
    resolved_device = resolve_device(device)
    device_type = resolved_device.partition(":")[0]
    tokenizer = AutoTokenizer.from_pretrained(
        config.model_id, revision=config.model_revision, trust_remote_code=True
    )
    model = AutoModelForCausalLM.from_pretrained(
        config.model_id, revision=config.model_revision, trust_remote_code=True
    )
    model.to(resolved_device)
    model.train()
    optimizer = AdamW(
        model.parameters(),
        lr=config.learning_rate,
        weight_decay=config.weight_decay,
    )
    batches = _batches(triples, config.batch_size)
    available_steps = len(batches) * config.epochs
    update_steps = min(available_steps, config.max_steps or available_steps)
    scheduler = get_linear_schedule_with_warmup(
        optimizer, int(update_steps * config.warmup_ratio), update_steps
    )
    optimizer.zero_grad(set_to_none=True)
    amp_dtype = torch.float16 if config.precision == "fp16" else torch.bfloat16
    step = 0
    output_dir.mkdir(parents=True, exist_ok=True)
    started_at = datetime.now(UTC)
    started_clock = time.monotonic()
    for epoch in range(config.epochs):
        for batch_index, batch in enumerate(batches, 1):
            texts, counts = _candidate_texts(batch, instruction)
            with torch.autocast(
                device_type=device_type,
                dtype=amp_dtype,
                enabled=config.precision in {"fp16", "bf16"},
            ):
                true_logits, false_logits = _candidate_logits(
                    model, tokenizer, texts, config, resolved_device
                )
                total = None
                offset = 0
                for count in counts:
                    triple_loss = pointwise_triple_loss(
                        true_logits[offset],
                        false_logits[offset],
                        true_logits[offset + 1 : offset + count],
                        false_logits[offset + 1 : offset + count],
                    )
                    total = triple_loss if total is None else total + triple_loss
                    offset += count
                loss = total / len(counts)
            (loss / config.gradient_accumulation_steps).backward()
            should_update = (
                batch_index % config.gradient_accumulation_steps == 0 or batch_index == len(batches)
            )
            if not should_update:
                continue
            gradient_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            if step == 1 or step % config.log_every_steps == 0 or step == update_steps:
                progress = {
                    "event": "rerank_training_progress",
                    "step": step,
                    "total_steps": update_steps,
                    "epoch": epoch + batch_index / len(batches),
                    "loss": float(loss.detach().cpu()),
                    "gradient_norm": float(gradient_norm.detach().cpu()),
                }
                print(json.dumps(progress), flush=True)
            if step >= update_steps:
                break
        if step >= update_steps:
            break
    if step == 0:
        raise RuntimeError("rerank training completed without a successful optimizer step")
    model.save_pretrained(output_dir)
    tokenizer.save_pretrained(output_dir)
    finished_at = datetime.now(UTC)
    receipt = {
        "config": asdict(config),
        "model_type": "rerank",
        "scoring": "yes_no_logit_softmax",
        "true_token_id": TRUE_TOKEN_ID,
        "false_token_id": FALSE_TOKEN_ID,
        "instruction": instruction,
        "pairs": len(rows),
        "triples": len(triples),
        "pairs_sha256": _sha256(pairs_path),
        "optimizer_steps": step,
        "started_at": started_at.isoformat(),
        "finished_at": finished_at.isoformat(),
        "duration_seconds": time.monotonic() - started_clock,
        "device": resolved_device,
        "torch_version": torch.__version__,
    }
    (output_dir / "training_receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
    return receipt

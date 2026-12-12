"""Pure pipeline planning for the hard-negative embedding run.

Every stage of the Modal run is expressed as an immutable plan of argv lists
before anything executes, so the plan is inspectable and testable without
importing ``modal`` or ``torch`` and without touching the filesystem beyond the
explicit slice helper.
"""

from __future__ import annotations

import math
import random
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

OUT_DIR = "/root/out"
DATA_DIR = "/root/data"
CONFIG_SOURCE = "configs/lfm3-embed.toml"
CONFIG_RUNTIME = "/root/lfm3-embed.runtime.toml"
DEFAULT_RETRIEVER = "RESMP-DEV/LFM3-1.7B-Embed-mixv2-2000steps"
MINED_FULL_NAME = "train.mined.full.jsonl"
MINED_SMOKE_NAME = "train.mined.smoke.jsonl"
MINING_REPORT_NAME = "mining-report.json"
RECEIPT_NAME = "run-receipt.json"

EVALUATION_ARGV = ("python", "-m", "lfm25_embedding_trainer.evaluation")
MINER_SCRIPT = "scripts/mine_negatives_dense.py"


def epoch_steps(rows: int, batch_size: int, gradient_accumulation_steps: int) -> int:
    """Steps of one full epoch: ceil(rows / batch_size / grad_accum)."""
    if rows < 0:
        raise ValueError("rows must be non-negative")
    if batch_size <= 0 or gradient_accumulation_steps <= 0:
        raise ValueError("batch_size and gradient_accumulation_steps must be positive")
    return math.ceil(rows / batch_size / gradient_accumulation_steps)


def is_due(step: int, every: int, total: int) -> bool:
    """Whether a cadence fires at ``step`` for a run of ``total`` steps."""
    return every > 0 and step % every == 0 and step < total


def next_chunk_steps(done: int, total: int, chunk: int) -> int:
    """Steps for the next resumable chunk: ``chunk``, or what remains."""
    if done < 0 or total < 0 or chunk <= 0:
        raise ValueError("done and total must be non-negative and chunk positive")
    return max(0, min(chunk, total - done))


def fits_deadline(
    remaining_seconds: float, estimated_seconds: float, reserve_seconds: float = 600.0
) -> bool:
    """Whether a chunk fits before the runtime's deadline.

    ``reserve_seconds`` covers pushing the checkpoint after the chunk; a chunk
    that cannot be pushed is a chunk of training lost when the runtime goes.
    """
    return remaining_seconds - reserve_seconds >= estimated_seconds


def mined_cache_complete(path: str | Path, expected_rows: int) -> bool:
    """True only when the mined JSONL exists and holds exactly the expected rows."""
    path = Path(path)
    if not path.is_file():
        return False
    rows = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows += 1
    return rows == expected_rows


def slice_jsonl(source: str | Path, target: str | Path, rows: int) -> Path:
    """Write the first ``rows`` non-empty lines of ``source`` to ``target``."""
    if rows < 0:
        raise ValueError("rows must be non-negative")
    source = Path(source)
    target = Path(target)
    target.parent.mkdir(parents=True, exist_ok=True)
    written = 0
    with source.open(encoding="utf-8") as src, target.open("w", encoding="utf-8") as dst:
        for line in src:
            if written >= rows:
                break
            if not line.strip():
                continue
            dst.write(line)
            written += 1
    return target


def sample_rows(source: str | Path, target: str | Path, rows: int, seed: int) -> Path:
    """Write a seeded uniform sample of ``rows`` non-empty lines to ``target``.

    Reservoir sampling keeps the natural source mix of the file, unlike a
    head slice or an equal-per-source draw, and the selected lines are written
    back in file order so the result depends only on the seed.
    """
    if rows <= 0:
        raise ValueError("rows must be positive")
    source = Path(source)
    target = Path(target)
    rng = random.Random(seed)
    reservoir: list[tuple[int, str]] = []
    seen = 0
    with source.open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            seen += 1
            if len(reservoir) < rows:
                reservoir.append((seen, line))
            else:
                index = rng.randrange(seen)
                if index < rows:
                    reservoir[index] = (seen, line)
    if seen < rows:
        raise ValueError(f"asked for {rows} rows from a file of {seen}")
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("".join(line for _, line in sorted(reservoir)), encoding="utf-8")
    return target


def _evaluation_argv(model: str, pairs: str, output: str, batch_size: int = 32) -> tuple[str, ...]:
    argv = (*EVALUATION_ARGV, "--model", model, "--pairs", pairs, "--output", output)
    return argv if batch_size == 32 else (*argv, "--batch-size", str(batch_size))


def _mine_argv(
    *,
    train_path: str,
    mined_path: str,
    retriever_path: str,
    dev_path: str,
    test_path: str,
    k: int,
    n: int,
    limit: int,
) -> tuple[str, ...]:
    argv = [
        "python",
        MINER_SCRIPT,
        "--input",
        train_path,
        "--output",
        mined_path,
        "--model",
        retriever_path,
        "--device",
        "cuda",
        "--k",
        str(k),
        "--n",
        str(n),
        "--negative-scope",
        "strict",
        "--exclude-positives-from",
        dev_path,
        "--exclude-positives-from",
        test_path,
        "--doc-batch",
        "64",
        "--query-batch",
        "128",
    ]
    if limit > 0:
        argv += ["--limit", str(limit)]
    return tuple(argv)


def build_plan(
    rows: int,
    batch_size: int,
    gradient_accumulation_steps: int,
    *,
    packaged_model: str = "/root/lfm3-1.7b-base-st",
    eval_rows: int = 0,
    mine_limit: int = 0,
    max_steps_override: int = 0,
    checkpoint_every_steps: int = 0,
    validate_every_steps: int = 0,
    k: int = 50,
    n: int = 7,
    retriever_repo: str = DEFAULT_RETRIEVER,
    out_dir: str | Path = OUT_DIR,
    data_dir: str | Path = DATA_DIR,
    validation_pairs: str | Path | None = None,
    train_path: str | Path | None = None,
    eval_batch_size: int = 32,
    config_source: str = CONFIG_SOURCE,
    config_runtime: str | Path = CONFIG_RUNTIME,
) -> Plan:
    """Build every argv list and override of the hard-negative pipeline."""
    out_dir = Path(out_dir)
    data_dir = Path(data_dir)
    expected_steps = max_steps_override
    if expected_steps <= 0:
        expected_steps = epoch_steps(rows, batch_size, gradient_accumulation_steps)
    mined_path = data_dir / (MINED_SMOKE_NAME if mine_limit > 0 else MINED_FULL_NAME)
    training_file = Path(train_path) if train_path else data_dir / "train.jsonl"
    if mine_limit == 0 and training_file != data_dir / "train.jsonl":
        # A subset has its own negatives; never reuse the full-set cache for it.
        mined_path = data_dir / f"train.mined.{rows}r.jsonl"
    model_dir = out_dir / "model"
    dev_path = data_dir / "dev.jsonl"
    test_path = data_dir / "test.jsonl"
    validation_path = Path(validation_pairs) if validation_pairs else dev_path
    if eval_rows > 0:
        baseline_dev_pairs = str(out_dir / "baseline-dev.jsonl")
        baseline_test_pairs = str(out_dir / "baseline-test.jsonl")
    else:
        baseline_dev_pairs = str(dev_path)
        baseline_test_pairs = str(test_path)
    config_overrides: dict[str, Any] = {
        "model_id": packaged_model,
        "max_steps": expected_steps,
        "batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "checkpoint_every_steps": checkpoint_every_steps,
        "validate_every_steps": validate_every_steps,
        "gradient_checkpointing": True,
    }
    return Plan(
        baseline_dev=_evaluation_argv(
            packaged_model,
            baseline_dev_pairs,
            str(out_dir / "baseline-dev.json"),
            eval_batch_size,
        ),
        baseline_test=_evaluation_argv(
            packaged_model,
            baseline_test_pairs,
            str(out_dir / "baseline-test.json"),
            eval_batch_size,
        ),
        mine=_mine_argv(
            train_path=str(training_file),
            mined_path=str(mined_path),
            retriever_path=str(data_dir / "retriever"),
            dev_path=str(dev_path),
            test_path=str(test_path),
            k=k,
            n=n,
            limit=mine_limit,
        ),
        train=(
            "lfm25-embed",
            "train",
            str(mined_path),
            "--config",
            str(config_runtime),
            "--output",
            str(model_dir),
            "--validation-pairs",
            str(validation_path),
        ),
        eval_dev=_evaluation_argv(
            str(model_dir),
            str(dev_path),
            str(out_dir / "trained-dev.json"),
            eval_batch_size,
        ),
        eval_test=_evaluation_argv(
            str(model_dir),
            str(test_path),
            str(out_dir / "trained-test.json"),
            eval_batch_size,
        ),
        expected_steps=expected_steps,
        artifacts={
            "baseline_dev": (out_dir / "baseline-dev.json").name,
            "baseline_test": (out_dir / "baseline-test.json").name,
            "mining_report": MINING_REPORT_NAME,
            "trained_dev": (out_dir / "trained-dev.json").name,
            "trained_test": (out_dir / "trained-test.json").name,
            "receipt": RECEIPT_NAME,
        },
        config_overrides=config_overrides,
        config_source=config_source,
        config_runtime=str(config_runtime),
        retriever_repo=retriever_repo,
        retriever_path=str(data_dir / "retriever"),
        mined_path=str(mined_path),
        mined_full_path=str(data_dir / MINED_FULL_NAME),
        eval_rows=eval_rows,
        mine_limit=mine_limit,
        expected_train_rows=rows,
        validation_pairs=str(validation_path),
        train_path=str(training_file),
    )


@dataclass(frozen=True)
class Plan:
    """Immutable argv plan of one hard-negative training run."""

    baseline_dev: tuple[str, ...]
    baseline_test: tuple[str, ...]
    mine: tuple[str, ...]
    train: tuple[str, ...]
    eval_dev: tuple[str, ...]
    eval_test: tuple[str, ...]
    expected_steps: int
    artifacts: Mapping[str, str]
    config_overrides: dict[str, Any] = field(default_factory=dict)
    config_source: str = CONFIG_SOURCE
    config_runtime: str = CONFIG_RUNTIME
    retriever_repo: str = DEFAULT_RETRIEVER
    retriever_path: str = ""
    mined_path: str = ""
    mined_full_path: str = ""
    eval_rows: int = 0
    mine_limit: int = 0
    expected_train_rows: int = 0
    validation_pairs: str = ""
    train_path: str = ""

    def as_dict(self) -> dict[str, Any]:
        """JSON-safe view of the plan for the run receipt."""
        return {
            "baseline_dev": list(self.baseline_dev),
            "baseline_test": list(self.baseline_test),
            "mine": list(self.mine),
            "train": list(self.train),
            "eval_dev": list(self.eval_dev),
            "eval_test": list(self.eval_test),
            "expected_steps": self.expected_steps,
            "artifacts": dict(self.artifacts),
            "config_overrides": dict(self.config_overrides),
            "config_source": self.config_source,
            "config_runtime": self.config_runtime,
            "retriever_repo": self.retriever_repo,
            "retriever_path": self.retriever_path,
            "mined_path": self.mined_path,
            "mined_full_path": self.mined_full_path,
            "eval_rows": self.eval_rows,
            "mine_limit": self.mine_limit,
            "expected_train_rows": self.expected_train_rows,
            "validation_pairs": self.validation_pairs,
            "train_path": self.train_path,
        }

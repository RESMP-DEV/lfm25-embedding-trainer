#!/usr/bin/env python3
"""Headless training driver for LFM3 on a Colab GPU.

This replaces the manual-upload notebook pattern: the script checks out the
repository, pulls the private mix from Hugging Face, trains, pushes the
checkpoint back to a private model repo and evaluates on the held-out
partition, all from environment variables. It runs unchanged in a Colab cell:

    %env LFM3_STEPS=600
    %env LFM3_BATCH=4
    %env LFM3_PUSH_REPO=RESMP-DEV/lfm3-embed-colab
    !python /content/repo/deploy/colab_lfm3_train.py

Environment variables:

``HF_TOKEN``
    Hugging Face token. When it is absent the token is read from
    ``/content/hf_token`` and then from ``./hf_token``. The private mix repo and
    the model push both need it.
``LFM3_REPO_REF``
    Repository ref to check out, ``main`` by default.
``LFM3_DATASET_REPO``
    Dataset repo holding ``train.jsonl``, ``dev.jsonl`` and ``test.jsonl``,
    ``RESMP-DEV/lfm3-embed-mix-v2`` by default.
``LFM3_MODEL_TYPE``
    ``embed`` or ``rerank``, ``embed`` by default.
``LFM3_STEPS``
    Optimizer steps, 600 by default.
``LFM3_BATCH``
    Batch size, 4 by default.
``LFM3_MAX_LEN``
    Maximum sequence length, 512 by default.
``LFM3_GRAD_CKPT``
    ``1`` enables gradient checkpointing, ``0`` disables it, on by default.
``LFM3_PUSH_REPO``
    Private model repo that receives the checkpoint,
    ``RESMP-DEV/lfm3-embed-colab`` by default.

The exit code is 0 only when training and evaluation both succeeded.
"""

from __future__ import annotations

import itertools
import json
import os
import subprocess
import sys
import time
import tomllib
from pathlib import Path

REPO_URL = "https://github.com/RESMP-DEV/lfm25-embedding-trainer"
REPO_DIR = Path("/content/repo")
BASE_MODEL = "LiquidAI/LFM3-1.7B-Base"
PACKAGED_DIR = Path("/content/LFM3-1.7B-Base-st")
DATA_DIR = Path("/content/data")
OUT_DIR = Path("/content/runs")
RUNTIME_CONFIG = Path("/content/lfm3-colab.runtime.toml")
DEFAULT_REPO_REF = "main"
DEFAULT_DATASET_REPO = "RESMP-DEV/lfm3-embed-mix-v2"
DEFAULT_PUSH_REPO = "RESMP-DEV/lfm3-embed-colab"
DEFAULT_CONFIG = "configs/lfm3-embed.toml"
DATASET_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl")
DEV_SAMPLE_ROWS = 2000
TEST_SAMPLE_ROWS = 1000
EMBEDDING_DIMENSION = "2048"
MODEL_TYPES = ("embed", "rerank")


def _env(name: str, default: str) -> str:
    """Read one environment variable, falling back to a default."""
    value = os.environ.get(name, "").strip()
    return value or default


def _env_int(name: str, default: int) -> int:
    """Read one integer environment variable."""
    raw = os.environ.get(name, "").strip()
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise SystemExit(f"{name} must be an integer, got {raw!r}") from exc


def _hf_token() -> str | None:
    """Return the Hugging Face token from the environment or a token file."""
    token = os.environ.get("HF_TOKEN", "").strip()
    if token:
        return token
    for candidate in (Path("/content/hf_token"), Path.cwd() / "hf_token"):
        if candidate.is_file():
            text = candidate.read_text(encoding="utf-8").strip()
            if text:
                print(f"[hf] token read from {candidate}", flush=True)
                return text
    return None


def _sh(command: list[str], timeout: int = 1800) -> subprocess.CompletedProcess[str]:
    """Run one command and report a bounded tail of its output."""
    print("RUN", " ".join(command)[:300], flush=True)
    try:
        proc = subprocess.run(command, capture_output=True, text=True, timeout=timeout)
    except (FileNotFoundError, subprocess.TimeoutExpired) as exc:
        print("FAILED", command[0], f"{type(exc).__name__}: {exc}"[:400], flush=True)
        return subprocess.CompletedProcess(command, 127, "", f"{type(exc).__name__}: {exc}")
    if proc.returncode != 0:
        print("FAILED", command[0], proc.stdout[-2000:], proc.stderr[-2000:], flush=True)
    return proc


def _install_dependencies() -> None:
    """Install the trainer and its runtime dependencies into the system python."""
    _sh([sys.executable, "-m", "pip", "install", "-q", "uv"])
    _sh([sys.executable, "-m", "uv", "pip", "install", "--system", "-e", str(REPO_DIR)])
    _sh(
        [
            sys.executable,
            "-m",
            "uv",
            "pip",
            "install",
            "--system",
            "transformers>=5.24.1,<6",
            "sentence-transformers>=5.1,<6",
            "accelerate",
            "huggingface_hub",
            "pyarrow",
            "tomli-w",
        ]
    )


def _sync_repo(repo_ref: str) -> None:
    """Clone the repo, or fetch and reset a cached clone, then check out the ref."""
    if (REPO_DIR / ".git").is_dir():
        _sh(["git", "-C", str(REPO_DIR), "fetch", "--all", "--prune"])
        _sh(["git", "-C", str(REPO_DIR), "reset", "--hard"])
        _sh(["git", "-C", str(REPO_DIR), "clean", "-fdx"])
    else:
        _sh(["git", "clone", "--filter=blob:none", f"{REPO_URL}.git", str(REPO_DIR)])
    checkout = _sh(["git", "-C", str(REPO_DIR), "checkout", "--force", repo_ref])
    if checkout.returncode != 0:
        raise SystemExit(f"cannot check out {repo_ref!r}")
    head = _sh(["git", "-C", str(REPO_DIR), "rev-parse", "HEAD"])
    print(f"[repo] {repo_ref} at {head.stdout.strip()}", flush=True)


def _login(token: str | None) -> bool:
    """Authenticate with the Hugging Face hub when a token is available."""
    if token is None:
        print("[hf] no token found, the private mix and the push need one", flush=True)
        return False
    import huggingface_hub

    huggingface_hub.login(token=token, add_to_git_credential=False)
    print("[hf] logged in", flush=True)
    return True


def _disable_kernels(model_dir: Path) -> None:
    """Write use_kernels false into the checkpoint config so transformers stays eager."""
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return
    data = json.loads(config_path.read_text())
    if data.get("use_kernels") is False:
        return
    data["use_kernels"] = False
    config_path.write_text(json.dumps(data, indent=2))
    print(f"[base] set use_kernels=false in {config_path}", flush=True)


def _prepare_base(model_type: str) -> str:
    """Download the base checkpoint and package it for the embed mode.

    The rerank mode trains the plain causal LM, so it uses the checkpoint
    directly. The embed mode uses the Sentence Transformers layout, packaged
    with ``--force`` so a rerun replaces the previous layout instead of failing.
    """
    from huggingface_hub import snapshot_download

    started = time.time()
    base = snapshot_download(
        BASE_MODEL,
        allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja", "*.txt"],
    )
    print(f"[base] {base} in {round(time.time() - started, 1)}s", flush=True)
    _disable_kernels(Path(base))
    if model_type == "rerank":
        return str(base)
    packaged = _sh(
        [
            sys.executable,
            str(REPO_DIR / "scripts/package_lfm3_st.py"),
            str(base),
            str(PACKAGED_DIR),
            EMBEDDING_DIMENSION,
            "--force",
        ]
    )
    if packaged.returncode != 0:
        raise SystemExit("packaging the base checkpoint failed")
    return str(PACKAGED_DIR)


def _download_dataset(dataset_repo: str) -> dict[str, Path]:
    """Pull the prepared train/dev/test partitions from the dataset repo."""
    from huggingface_hub import hf_hub_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in DATASET_FILES:
        path = hf_hub_download(
            dataset_repo,
            name,
            repo_type="dataset",
            local_dir=str(DATA_DIR),
        )
        print(f"[data] {name} {os.path.getsize(path)} bytes", flush=True)
        paths[name] = Path(path)
    return paths


def _head(source: Path, target: Path, rows: int) -> Path:
    """Write the first rows of one JSONL file to another file."""
    with source.open("r", encoding="utf-8") as handle:
        head = list(itertools.islice(handle, rows))
    target.write_text("".join(head), encoding="utf-8")
    print(f"[data] {target.name} {len(head)} rows", flush=True)
    return target


def _write_runtime_config(
    model_id: str,
    *,
    steps: int,
    batch: int,
    max_len: int,
    grad_ckpt: bool,
    model_type: str,
) -> Path:
    """Build the runtime config from the repo config plus the run overrides."""
    import tomli_w

    source = REPO_DIR / DEFAULT_CONFIG
    if not source.is_file():
        raise SystemExit(f"config {DEFAULT_CONFIG!r} does not exist in {REPO_DIR}")
    data = tomllib.loads(source.read_text(encoding="utf-8"))
    data["model_id"] = model_id
    data["max_steps"] = steps
    data["batch_size"] = batch
    data["max_length"] = max_len
    data["gradient_checkpointing"] = grad_ckpt
    data["model_type"] = model_type
    RUNTIME_CONFIG.write_text(tomli_w.dumps(data), encoding="utf-8")
    print("[config]\n" + RUNTIME_CONFIG.read_text(encoding="utf-8"), flush=True)
    return RUNTIME_CONFIG


def _push(push_repo: str, model_dir: Path, artifact: Path | None = None) -> bool:
    """Upload the checkpoint and its artifact to a private model repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(push_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(folder_path=str(model_dir), repo_id=push_repo, repo_type="model")
    if artifact is not None and artifact.is_file():
        api.upload_file(
            path_or_fileobj=str(artifact),
            path_in_repo=artifact.name,
            repo_id=push_repo,
            repo_type="model",
        )
    print(f"[push] {model_dir} -> {push_repo}", flush=True)
    return True


def main() -> int:
    """Run the whole headless flow and report a non-zero exit on any failure."""
    repo_ref = _env("LFM3_REPO_REF", DEFAULT_REPO_REF)
    dataset_repo = _env("LFM3_DATASET_REPO", DEFAULT_DATASET_REPO)
    push_repo = _env("LFM3_PUSH_REPO", DEFAULT_PUSH_REPO)
    model_type = _env("LFM3_MODEL_TYPE", "embed")
    steps = _env_int("LFM3_STEPS", 600)
    batch = _env_int("LFM3_BATCH", 4)
    max_len = _env_int("LFM3_MAX_LEN", 512)
    grad_ckpt = bool(_env_int("LFM3_GRAD_CKPT", 1))

    if model_type not in MODEL_TYPES:
        raise SystemExit(f"LFM3_MODEL_TYPE must be one of {MODEL_TYPES}, got {model_type!r}")
    if batch < 1:
        raise SystemExit("LFM3_BATCH must be positive")

    try:
        import torch

        print(
            "ENV",
            torch.cuda.get_device_name(0),
            torch.__version__,
            flush=True,
        )
    except Exception as exc:
        print(f"ENV torch unavailable: {type(exc).__name__}: {exc}", flush=True)

    _sync_repo(repo_ref)
    _install_dependencies()
    _login(_hf_token())

    model_id = _prepare_base(model_type)
    data = _download_dataset(dataset_repo)
    dev_sample = _head(data["dev.jsonl"], DATA_DIR / "dev-sample.jsonl", DEV_SAMPLE_ROWS)
    test_sample = _head(data["test.jsonl"], DATA_DIR / "test-1k.jsonl", TEST_SAMPLE_ROWS)

    _write_runtime_config(
        model_id,
        steps=steps,
        batch=batch,
        max_len=max_len,
        grad_ckpt=grad_ckpt,
        model_type=model_type,
    )

    model_dir = OUT_DIR / "model"
    started = time.time()
    train = _sh(
        [
            sys.executable,
            "-m",
            "lfm25_embedding_trainer.cli",
            "train",
            str(data["train.jsonl"]),
            "--config",
            str(RUNTIME_CONFIG),
            "--output",
            str(model_dir),
            "--validation-pairs",
            str(dev_sample),
        ],
        timeout=10 * 3600,
    )
    print("TRAIN_SECONDS", round(time.time() - started, 1), flush=True)
    print("TRAIN_RC", train.returncode, flush=True)
    print("TRAIN_STDOUT_TAIL", train.stdout[-4000:], flush=True)
    print("TRAIN_STDERR_TAIL", train.stderr[-2500:], flush=True)
    if train.returncode != 0:
        print("TRAIN_FAILED", flush=True)
        return 1

    # The checkpoint goes back to the hub before the evaluation, so a failed
    # evaluation never costs the trained weights.
    try:
        _push(push_repo, model_dir)
    except Exception as exc:
        print("PUSH_FAILED", f"{type(exc).__name__}: {exc}"[:400], flush=True)

    if model_type == "rerank":
        receipt = model_dir / "training_receipt.json"
        if receipt.is_file():
            print("RERANK_RECEIPT", receipt.read_text(encoding="utf-8")[:4000], flush=True)
        else:
            print("RERANK_RECEIPT missing", flush=True)
            return 1
        rerank_evaluation = OUT_DIR / "rerank_evaluation.json"
        evaluate = _sh(
            [
                sys.executable,
                "-m",
                "lfm25_embedding_trainer.cli",
                "rerank-evaluate",
                str(model_dir),
                str(test_sample),
                "--output",
                str(rerank_evaluation),
            ],
            timeout=4 * 3600,
        )
        print("EVAL_RC", evaluate.returncode, flush=True)
        if rerank_evaluation.is_file():
            print("EVAL_JSON", rerank_evaluation.read_text(encoding="utf-8")[:4000], flush=True)
        if evaluate.returncode != 0:
            print("EVAL_FAILED", flush=True)
            return 1
        try:
            _push(push_repo, model_dir, rerank_evaluation)
        except Exception as exc:
            print("PUSH_FAILED", f"{type(exc).__name__}: {exc}"[:400], flush=True)
        print("DONE", flush=True)
        return 0

    evaluation = OUT_DIR / "evaluation.json"
    evaluate = _sh(
        [
            sys.executable,
            "-m",
            "lfm25_embedding_trainer.evaluation",
            "--model",
            str(model_dir),
            "--pairs",
            str(test_sample),
            "--output",
            str(evaluation),
        ],
        timeout=4 * 3600,
    )
    print("EVAL_RC", evaluate.returncode, flush=True)
    if evaluation.is_file():
        print("EVAL_JSON", evaluation.read_text(encoding="utf-8")[:4000], flush=True)
    if evaluate.returncode != 0:
        print("EVAL_FAILED", flush=True)
        return 1
    try:
        _push(push_repo, model_dir, evaluation)
    except Exception as exc:
        print("PUSH_FAILED", f"{type(exc).__name__}: {exc}"[:400], flush=True)
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

"""Train LFM3-1.7B-Base as an embedding model on Modal.

Run a cheap smoke first:
    modal run deploy/modal_train.py --gpu T4 --max-steps 5

Then the real run:
    modal run deploy/modal_train.py --gpu L40S --max-steps 2000

The base checkpoint is pulled from Hugging Face into a cached volume, packaged
into the Sentence Transformers layout with last-token pooling, trained on the
document-disjoint split, and evaluated on the held-out test partition. The
evaluate JSON artifact is printed at the end so the measured numbers are
readable without opening the container.
"""

from __future__ import annotations

import json
import re
import shlex
import subprocess
from pathlib import Path

import modal

REPO_URL = "https://github.com/RESMP-DEV/lfm25-embedding-trainer"
REPO_COMMIT = "3fc02bb"
REPO_DIR = Path("/root/repo")
BASE_MODEL = "LiquidAI/LFM3-1.7B-Base"
BASE_SNAPSHOT = Path("/root/hf/base/LFM3-1.7B-Base")
PACKAGED = Path("/root/lfm3-1.7b-base-st")
OUT_DIR = Path("/root/out")
DATA_DIR = Path("/root/data")
SPLIT_DIR = DATA_DIR / "splits"
CONFIG_SOURCE = REPO_DIR / "configs/lfm3-embed.toml"
CONFIG_RUNTIME = Path("/root/lfm3-embed.runtime.toml")

hf_volume = modal.Volume.from_name("lfm3-hf-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("lfm3-embed-data", create_if_missing=True)
VOLUMES = {"/root/hf": hf_volume, "/root/data": data_volume}

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ca-certificates")
    .run_commands("pip install --no-cache-dir uv")
    .run_commands(
        f"git clone --filter=blob:none {REPO_URL} {REPO_DIR} "
        f"&& git -C {REPO_DIR} checkout {REPO_COMMIT}"
    )
    .run_commands(f'cd {REPO_DIR} && uv pip install --system --break-system-packages ".[train]"')
    # The kernels package tries to swap LFM3's conv layers for a fused kernel
    # whose forward signature does not match, which aborts model loading.
    # Remove it so transformers falls back to the eager implementation.
    .run_commands("pip uninstall -y kernels || true")
    .env(
        {
            "HF_HOME": "/root/hf",
            "PYTHONUNBUFFERED": "1",
            "TRANSFORMERS_USE_KERNELS": "false",
            "KERNELS_DISABLE": "1",
        }
    )
)

app = modal.App("lfm3-embed-train")


def _run(command: list[str]) -> str:
    """Run one command in the repo and fail loudly with its output."""
    proc = subprocess.run(command, cwd=REPO_DIR, capture_output=True, text=True)
    if proc.returncode != 0:
        raise RuntimeError(
            f"command failed ({proc.returncode}): {shlex.join(command)}\n"
            f"--- stdout tail ---\n{proc.stdout[-4000:]}\n"
            f"--- stderr tail ---\n{proc.stderr[-4000:]}"
        )
    return proc.stdout


def _disable_kernels(model_dir: Path) -> None:
    """Write use_kernels false into a checkpoint config so transformers stays eager.

    transformers otherwise asks for the kernels package, which either swaps LFM3
    conv layers for a fused kernel with a mismatched forward signature or, if the
    package is absent, raises before the model is constructed.
    """
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return
    data = json.loads(config_path.read_text())
    if data.get("use_kernels") is False:
        return
    data["use_kernels"] = False
    config_path.write_text(json.dumps(data, indent=2))
    print(f"[package] set use_kernels=false in {config_path}")


def _download_base() -> None:
    """Pull the base checkpoint into the cached volume once, then force eager kernels."""
    if not (BASE_SNAPSHOT / "model.safetensors").exists():
        from huggingface_hub import snapshot_download

        print(f"[base] downloading {BASE_MODEL}")
        snapshot_download(
            repo_id=BASE_MODEL,
            local_dir=str(BASE_SNAPSHOT),
            allow_patterns=["*.json", "*.safetensors", "*.py", "*.jinja", "*.txt"],
        )
    else:
        print(f"[base] cached at {BASE_SNAPSHOT}")
    _disable_kernels(BASE_SNAPSHOT)


def _write_runtime_config(max_steps: int) -> None:
    """Point the config at the packaged checkpoint and cap the step count."""
    config = CONFIG_SOURCE.read_text()
    config = re.sub(
        r'^model_id = ".*"$',
        f'model_id = "{PACKAGED}"',
        config,
        flags=re.MULTILINE,
    )
    config = re.sub(r"^max_steps = .*$", f"max_steps = {max_steps}", config, flags=re.MULTILINE)
    CONFIG_RUNTIME.write_text(config)


def _train(max_steps: int, batch_size: int | None, push_repo: str | None) -> dict:
    _download_base()

    if not (PACKAGED / "modules.json").exists():
        print(f"[package] {BASE_SNAPSHOT} -> {PACKAGED}")
        _run(
            [
                "python",
                "scripts/package_lfm3_st.py",
                str(BASE_SNAPSHOT),
                str(PACKAGED),
                "2048",
            ]
        )

    _disable_kernels(PACKAGED)

    pairs = DATA_DIR / "train-4k-per-source.jsonl"
    if not pairs.exists():
        raise RuntimeError(
            f"missing {pairs}; upload it with: "
            "modal volume put lfm3-embed-data "
            "build/prime-sweep/train-4k-per-source.jsonl train-4k-per-source.jsonl"
        )

    SPLIT_DIR.mkdir(parents=True, exist_ok=True)
    # Always recompute: the split is deterministic, and a stale partition left on
    # the volume by an earlier partial run would silently shrink the eval.
    print(f"[split] {pairs} -> {SPLIT_DIR}")
    _run(
        [
            "python",
            "scripts/make_split.py",
            "--input",
            str(pairs),
            "--output-dir",
            str(SPLIT_DIR),
            "--fractions",
            "0.8",
            "0.1",
            "0.1",
        ]
    )

    _write_runtime_config(max_steps)
    if batch_size is not None:
        config = CONFIG_RUNTIME.read_text()
        config = re.sub(
            r"^batch_size = .*$", f"batch_size = {batch_size}", config, flags=re.MULTILINE
        )
        CONFIG_RUNTIME.write_text(config)

    model_dir = OUT_DIR / "model"
    print(f"[train] max_steps={max_steps} -> {model_dir}")
    _run(
        [
            "lfm25-embed",
            "train",
            str(SPLIT_DIR / "train.jsonl"),
            "--config",
            str(CONFIG_RUNTIME),
            "--output",
            str(model_dir),
            "--validation-pairs",
            str(SPLIT_DIR / "dev.jsonl"),
        ]
    )

    artifact = OUT_DIR / "evaluation.json"
    print(f"[evaluate] {model_dir} on {SPLIT_DIR / 'test.jsonl'}")
    _run(
        [
            "python",
            "-m",
            "lfm25_embedding_trainer.evaluation",
            "--model",
            str(model_dir),
            "--pairs",
            str(SPLIT_DIR / "test.jsonl"),
            "--output",
            str(artifact),
        ]
    )

    if push_repo:
        print(f"[push] {model_dir} -> {push_repo}")
        _run(
            [
                "huggingface-cli",
                "upload",
                push_repo,
                str(model_dir),
                ".",
            ]
        )

    return {
        "artifact": str(artifact),
        "evaluation": artifact.read_text(),
        "model_dir": str(model_dir),
    }


@app.function(
    image=image,
    gpu="T4",
    timeout=4 * 60 * 60,
    volumes=VOLUMES,
)
def run_t4(max_steps: int, batch_size: int | None, push_repo: str | None) -> dict:
    return _train(max_steps, batch_size, push_repo)


@app.function(
    image=image,
    gpu="L40S",
    timeout=12 * 60 * 60,
    volumes=VOLUMES,
)
def run_l40s(max_steps: int, batch_size: int | None, push_repo: str | None) -> dict:
    return _train(max_steps, batch_size, push_repo)


@app.function(
    image=image,
    gpu="L4",
    timeout=8 * 60 * 60,
    volumes=VOLUMES,
)
def run_l4(max_steps: int, batch_size: int | None, push_repo: str | None) -> dict:
    return _train(max_steps, batch_size, push_repo)


@app.local_entrypoint()
def main(
    gpu: str = "T4",
    max_steps: int = 5,
    batch_size: int | None = None,
    push_repo: str | None = None,
) -> None:
    """Train and evaluate. Use --gpu T4 --max-steps 5 for a smoke run."""
    runners = {"T4": run_t4, "L4": run_l4, "L40S": run_l40s}
    if gpu not in runners:
        raise SystemExit(f"unsupported gpu {gpu!r}; choose one of {sorted(runners)}")
    result = runners[gpu].remote(max_steps, batch_size, push_repo)
    print("=" * 72)
    print(f"artifact: {result['artifact']}")
    print(result["evaluation"])
    print("=" * 72)

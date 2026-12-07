"""Train LFM3-1.7B-Base as an embedding model or a reranker on Modal.

Run a cheap smoke first:
    modal run deploy/modal_train.py --gpu T4 --max-steps 5

Then the real run:
    modal run deploy/modal_train.py --gpu L40S --max-steps 2000 \
        --dataset-repo RESMP-DEV/lfm3-embed-mix-v2 --push-repo RESMP-DEV/lfm3-embed-mix-v2

The base checkpoint is pulled from Hugging Face into a cached volume, packaged
into the Sentence Transformers layout with last-token pooling, trained on the
document-disjoint split of a Hugging Face dataset repo, and evaluated on the
held-out test partition. The evaluation JSON artifact is printed at the end so
the measured numbers are readable without opening the container.

The repository is checked out from a parameterized ref, ``main`` by default.
The image caches one checkout, so a run that asks for another ref fetches it in
the container and reinstalls the package before training.

Authentication comes from the ``huggingface-secret`` Modal secret when that
secret exists, and otherwise from an ``HF_TOKEN`` environment variable on the
host, which is passed through to the container. Neither value is printed.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import tomllib
from pathlib import Path

import modal

REPO_URL = "https://github.com/RESMP-DEV/lfm25-embedding-trainer"
REPO_REF = "main"
REPO_DIR = Path("/root/repo")
BASE_MODEL = "LiquidAI/LFM3-1.7B-Base"
BASE_SNAPSHOT = Path("/root/hf/base/LFM3-1.7B-Base")
PACKAGED = Path("/root/lfm3-1.7b-base-st")
OUT_DIR = Path("/root/out")
DATA_DIR = Path("/root/data")
CONFIG_RUNTIME = Path("/root/lfm3-embed.runtime.toml")
HF_SECRET_NAME = "huggingface-secret"
DEFAULT_DATASET_REPO = "RESMP-DEV/lfm3-embed-mix-v2"
DEFAULT_CONFIG = "configs/lfm3-embed.toml"
DATASET_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl")
EMBEDDING_DIMENSION = "2048"
MODEL_TYPES = ("embed", "rerank")

hf_volume = modal.Volume.from_name("lfm3-hf-cache", create_if_missing=True)
data_volume = modal.Volume.from_name("lfm3-embed-data", create_if_missing=True)
VOLUMES = {"/root/hf": hf_volume, "/root/data": data_volume}


def _repo_sync_command(repo_ref: str) -> str:
    """Clone the repo, or refresh a cached clone, then check out one ref.

    The image caches the checkout, so the same command has to work for a fresh
    clone and for a clone that a previous build already put in the layer.
    """
    clone = f"git clone --filter=blob:none {REPO_URL} {REPO_DIR}"
    refresh = (
        f"git -C {REPO_DIR} fetch --all --prune"
        f" && git -C {REPO_DIR} reset --hard"
        f" && git -C {REPO_DIR} clean -fdx"
    )
    checkout = f"git -C {REPO_DIR} checkout --force {repo_ref}"
    return f"if [ -d {REPO_DIR}/.git ]; then {refresh}; else {clone}; fi && {checkout}"


image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "ca-certificates")
    .run_commands("pip install --no-cache-dir uv")
    .run_commands(_repo_sync_command(REPO_REF))
    .run_commands(
        f'cd {REPO_DIR} && uv pip install --system --break-system-packages ".[train]" tomli-w'
    )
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
            "LFM3_REPO_REF": REPO_REF,
        }
    )
)

app = modal.App("lfm3-embed-train")


def _hf_secret() -> modal.Secret | None:
    """Resolve the optional Hugging Face secret without failing when it is absent.

    The secret is optional by design: an unconfigured workspace must not break
    the run, so the caller falls back to the ``HF_TOKEN`` passthrough.
    """
    secret = modal.Secret.from_name(HF_SECRET_NAME)
    hydrate = getattr(secret, "hydrate", None)
    if hydrate is None:
        return secret
    try:
        hydrate()
    except Exception as exc:
        print(f"[hf] secret {HF_SECRET_NAME!r} is not configured ({exc})")
        return None
    return secret


_HF_SECRET = _hf_secret()
HF_SECRETS: list[modal.Secret] = [] if _HF_SECRET is None else [_HF_SECRET]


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


def _sync_repo(repo_ref: str) -> None:
    """Check out the requested ref, pulling cleanly when the image cached another one.

    The image already holds the checkout of the ref it was built with, so only a
    different ref needs a fetch. The package is reinstalled afterwards because
    the install is not editable.
    """
    baked = os.environ.get("LFM3_REPO_REF", REPO_REF)
    if repo_ref == baked:
        print(f"[repo] image checkout {baked!r} used as is")
        return
    print(f"[repo] image checkout {baked!r} differs from requested {repo_ref!r}")
    _run(["git", "-C", str(REPO_DIR), "fetch", "--all", "--prune"])
    _run(["git", "-C", str(REPO_DIR), "checkout", "--force", repo_ref])
    _run(["git", "-C", str(REPO_DIR), "reset", "--hard", repo_ref])
    _run(["git", "-C", str(REPO_DIR), "clean", "-fdx"])
    _run(["uv", "pip", "install", "--system", "--break-system-packages", ".[train]", "tomli-w"])
    print(f"[repo] checked out {repo_ref!r}")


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


def _download_dataset(dataset_repo: str) -> dict[str, Path]:
    """Pull the prepared train/dev/test partitions from the dataset repo.

    The mix repo already carries the document-disjoint split, so the container
    never recomputes a split from one flat pairs file.
    """
    from huggingface_hub import hf_hub_download

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    paths: dict[str, Path] = {}
    for name in DATASET_FILES:
        target = DATA_DIR / name
        if target.exists():
            print(f"[data] {name} cached at {target}")
        else:
            path = hf_hub_download(
                dataset_repo,
                name,
                repo_type="dataset",
                local_dir=str(DATA_DIR),
            )
            print(f"[data] {name} <- {dataset_repo} ({path})")
        paths[name] = target
    return paths


def _write_runtime_config(
    config: str,
    *,
    model_id: Path,
    max_steps: int,
    batch_size: int | None,
    model_type: str,
    gradient_checkpointing: bool,
) -> Path:
    """Build the runtime config from the repo config plus the run overrides.

    The overrides are applied to the parsed TOML and written back out, so a key
    the repo config does not carry yet, such as ``gradient_checkpointing``, is
    added without ever duplicating an existing key.
    """
    import tomli_w

    source = REPO_DIR / config
    if not source.is_file():
        raise RuntimeError(f"config {config!r} does not exist in {REPO_DIR}")
    data = tomllib.loads(source.read_text())
    data["model_id"] = str(model_id)
    data["max_steps"] = max_steps
    if batch_size is not None:
        data["batch_size"] = batch_size
    data["model_type"] = model_type
    data["gradient_checkpointing"] = gradient_checkpointing
    CONFIG_RUNTIME.write_text(tomli_w.dumps(data))
    print(f"[config] {source} -> {CONFIG_RUNTIME}")
    return CONFIG_RUNTIME


def _push_model(push_repo: str, model_dir: Path, artifact: Path | None) -> None:
    """Upload the checkpoint to a private Hugging Face model repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(push_repo, repo_type="model", private=True, exist_ok=True)
    try:
        api.update_repo(push_repo, repo_type="model", private=True)
    except Exception as exc:
        print(f"[push] could not restate private visibility ({exc})")
    print(f"[push] {model_dir} -> {push_repo}")
    api.upload_folder(folder_path=str(model_dir), repo_id=push_repo, repo_type="model")
    if artifact is not None and artifact.is_file():
        api.upload_file(
            path_or_fileobj=str(artifact),
            path_in_repo=artifact.name,
            repo_id=push_repo,
            repo_type="model",
        )


def _train(
    dataset_repo: str,
    config: str,
    repo_ref: str,
    max_steps: int,
    batch_size: int | None,
    model_type: str,
    gradient_checkpointing: bool,
    push_repo: str | None,
    hf_token: str | None,
) -> dict:
    """Train, evaluate and optionally push one LFM3 run."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    _sync_repo(repo_ref)
    _download_base()

    if model_type == "embed":
        model_id = PACKAGED
        if not (PACKAGED / "modules.json").exists():
            print(f"[package] {BASE_SNAPSHOT} -> {PACKAGED}")
            _run(
                [
                    "python",
                    "scripts/package_lfm3_st.py",
                    str(BASE_SNAPSHOT),
                    str(PACKAGED),
                    EMBEDDING_DIMENSION,
                    "--force",
                ]
            )
        _disable_kernels(PACKAGED)
    else:
        model_id = BASE_SNAPSHOT

    data = _download_dataset(dataset_repo)
    _write_runtime_config(
        config,
        model_id=model_id,
        max_steps=max_steps,
        batch_size=batch_size,
        model_type=model_type,
        gradient_checkpointing=gradient_checkpointing,
    )

    model_dir = OUT_DIR / "model"
    print(
        f"[train] max_steps={max_steps} model_type={model_type} "
        f"gradient_checkpointing={gradient_checkpointing} -> {model_dir}"
    )
    _run(
        [
            "lfm25-embed",
            "train",
            str(data["train.jsonl"]),
            "--config",
            str(CONFIG_RUNTIME),
            "--output",
            str(model_dir),
            "--validation-pairs",
            str(data["dev.jsonl"]),
        ]
    )

    artifact = OUT_DIR / "evaluation.json"
    if model_type == "embed":
        print(f"[evaluate] {model_dir} on {data['test.jsonl']}")
        _run(
            [
                "python",
                "-m",
                "lfm25_embedding_trainer.evaluation",
                "--model",
                str(model_dir),
                "--pairs",
                str(data["test.jsonl"]),
                "--output",
                str(artifact),
            ]
        )
    else:
        artifact = OUT_DIR / "rerank_evaluation.json"
        print(f"[evaluate] reranker on {data['test.jsonl']}")
        _run(
            [
                "lfm25-embed",
                "rerank-evaluate",
                str(model_dir),
                str(data["test.jsonl"]),
                "--output",
                str(artifact),
            ]
        )

    if push_repo:
        _push_model(push_repo, model_dir, artifact if artifact.is_file() else None)

    return {
        "artifact": str(artifact),
        "evaluation": artifact.read_text() if artifact.is_file() else "",
        "model_dir": str(model_dir),
    }


@app.function(
    image=image,
    gpu="T4",
    timeout=4 * 60 * 60,
    volumes=VOLUMES,
    secrets=HF_SECRETS,
)
def run_t4(
    dataset_repo: str,
    config: str,
    repo_ref: str,
    max_steps: int,
    batch_size: int | None,
    model_type: str,
    gradient_checkpointing: bool,
    push_repo: str | None,
    hf_token: str | None,
) -> dict:
    return _train(
        dataset_repo,
        config,
        repo_ref,
        max_steps,
        batch_size,
        model_type,
        gradient_checkpointing,
        push_repo,
        hf_token,
    )


@app.function(
    image=image,
    gpu="L4",
    timeout=8 * 60 * 60,
    volumes=VOLUMES,
    secrets=HF_SECRETS,
)
def run_l4(
    dataset_repo: str,
    config: str,
    repo_ref: str,
    max_steps: int,
    batch_size: int | None,
    model_type: str,
    gradient_checkpointing: bool,
    push_repo: str | None,
    hf_token: str | None,
) -> dict:
    return _train(
        dataset_repo,
        config,
        repo_ref,
        max_steps,
        batch_size,
        model_type,
        gradient_checkpointing,
        push_repo,
        hf_token,
    )


@app.function(
    image=image,
    gpu="L40S",
    timeout=12 * 60 * 60,
    volumes=VOLUMES,
    secrets=HF_SECRETS,
)
def run_l40s(
    dataset_repo: str,
    config: str,
    repo_ref: str,
    max_steps: int,
    batch_size: int | None,
    model_type: str,
    gradient_checkpointing: bool,
    push_repo: str | None,
    hf_token: str | None,
) -> dict:
    return _train(
        dataset_repo,
        config,
        repo_ref,
        max_steps,
        batch_size,
        model_type,
        gradient_checkpointing,
        push_repo,
        hf_token,
    )


@app.local_entrypoint()
def main(
    gpu: str = "T4",
    dataset_repo: str = DEFAULT_DATASET_REPO,
    config: str = DEFAULT_CONFIG,
    repo_ref: str = REPO_REF,
    max_steps: int = 5,
    batch_size: int | None = None,
    model_type: str = "embed",
    gradient_checkpointing: bool = True,
    push_repo: str | None = None,
) -> None:
    """Train and evaluate. Use --gpu T4 --max-steps 5 for a smoke run.

    Gradient checkpointing is on by default; pass --no-gradient-checkpointing to
    turn it off. The Hugging Face token is read from the host environment and
    passed through, so it never appears in the command line.
    """
    if model_type not in MODEL_TYPES:
        raise SystemExit(f"unsupported model_type {model_type!r}; choose one of {MODEL_TYPES}")
    runners = {"T4": run_t4, "L4": run_l4, "L40S": run_l40s}
    if gpu not in runners:
        raise SystemExit(f"unsupported gpu {gpu!r}; choose one of {sorted(runners)}")
    hf_token = os.environ.get("HF_TOKEN") or None
    result = runners[gpu].remote(
        dataset_repo=dataset_repo,
        config=config,
        repo_ref=repo_ref,
        max_steps=max_steps,
        batch_size=batch_size,
        model_type=model_type,
        gradient_checkpointing=gradient_checkpointing,
        push_repo=push_repo,
        hf_token=hf_token,
    )
    print("=" * 72)
    print(f"artifact: {result['artifact']}")
    print(result["evaluation"])
    print("=" * 72)

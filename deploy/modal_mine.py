"""Mine hard negatives for the LFM3 embedding mix on a Modal GPU.

Smoke run, 2000 rows, nothing uploaded:

    modal run deploy/modal_mine.py --gpu L40S --limit 2000 --dry-run

Full run, mined rows plus the mining report pushed to a private dataset repo:

    modal run deploy/modal_mine.py --gpu L40S \
        --push-repo RESMP-DEV/lfm3-embed-mix-v2-mined

The miner runs as a subprocess inside the container, so its progress lines and
its closing statistics land in the Modal logs. The mined rows and a small
mining report are then pushed to a private Hugging Face dataset repo.

The repository is checked out from a parameterized ref, ``main`` by default.
Authentication comes from the ``huggingface-secret`` Modal secret when that
secret exists, and otherwise from an ``HF_TOKEN`` environment variable on the
host, which is passed through to the container. Neither value is printed.

The module imports on a host that has neither the ``modal`` package nor
``torch``, so it stays lintable and inspectable in a plain virtualenv.
"""

from __future__ import annotations

import json
import os
import shlex
import subprocess
import time
from pathlib import Path
from typing import Any, Literal

try:
    import modal
except ModuleNotFoundError:  # the host virtualenvs have no modal package
    modal = None

REPO_URL = "https://github.com/RESMP-DEV/lfm25-embedding-trainer"
REPO_REF = "main"
REPO_DIR = Path("/content/repo")
DATA_DIR = Path("/content/data")
MODEL_DIR = Path("/content/model")
OUT_DIR = Path("/content/out")

HF_SECRET_NAME = "huggingface-secret"
DEFAULT_MODEL_REPO = "RESMP-DEV/LFM3-1.7B-Embed-mixv2-2000steps"
DEFAULT_DATASET_REPO = "RESMP-DEV/lfm3-embed-mix-v2"
DEFAULT_PUSH_REPO = "RESMP-DEV/lfm3-embed-mix-v2-mined"
DATASET_FILES = ("train.jsonl", "dev.jsonl", "test.jsonl")

MINED_NAME = "train.mined.jsonl"
REPORT_NAME = "mining-report.json"
CONFIG_NAME = "mining-config.json"

GPU_CHOICES = ("L4", "L40S", "A100")
DEFAULT_GPU = "L40S"
TIMEOUT_SECONDS = 6 * 60 * 60

DEFAULT_K = 50
DEFAULT_N = 7
NEGATIVE_SCOPE = "strict"
DOC_BATCH = 64
QUERY_BATCH = 128

GpuChoice = Literal["L4", "L40S", "A100"]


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


def _disable_kernels(model_dir: Path) -> None:
    """Write use_kernels false into a checkpoint config so transformers stays eager.

    transformers otherwise asks for the kernels package, which swaps LFM3 conv
    layers for a fused kernel with a mismatched forward signature or raises
    before the model is constructed.
    """
    config_path = model_dir / "config.json"
    if not config_path.exists():
        return
    data = json.loads(config_path.read_text())
    if data.get("use_kernels") is False:
        return
    data["use_kernels"] = False
    config_path.write_text(json.dumps(data, indent=2))
    print(f"[model] set use_kernels=false in {config_path}", flush=True)


def _download_model(model_repo: str) -> Path:
    """Pull the trained embedding checkpoint into the container."""
    from huggingface_hub import snapshot_download

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[model] downloading {model_repo} -> {MODEL_DIR}", flush=True)
    snapshot_download(
        repo_id=model_repo,
        repo_type="model",
        local_dir=str(MODEL_DIR),
    )
    _disable_kernels(MODEL_DIR)
    return MODEL_DIR


def _download_dataset(dataset_repo: str) -> dict[str, Path]:
    """Pull the prepared train/dev/test partitions from the dataset repo.

    The dev and test partitions are needed as exclusion partitions, so every
    positive of those partitions is kept out of the mined negatives.
    """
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
        print(f"[data] {name} <- {dataset_repo} ({path})", flush=True)
        paths[name] = path
    return paths


def _count_rows(path: Path) -> int:
    """Count the non-empty lines of a JSONL file without parsing them."""
    total = 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                total += 1
    return total


def _negatives_stats(path: Path) -> dict[str, Any]:
    """Summarize the negatives per mined row of an output JSONL file."""
    rows = 0
    total = 0
    minimum = 0
    maximum = 0
    with Path(path).open(encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            count = len(row.get("negatives") or [])
            rows += 1
            total += count
            if rows == 1 or count < minimum:
                minimum = count
            maximum = max(maximum, count)
    return {
        "rows": rows,
        "total_negatives": total,
        "min": minimum,
        "mean": (total / rows) if rows else 0.0,
        "max": maximum,
    }


def _gpu_name() -> str:
    """Return the GPU name, or a readable reason when it cannot be read."""
    try:
        import torch

        return torch.cuda.get_device_name(0)
    except Exception as exc:  # noqa: BLE001 - the report must never fail the run
        return f"unknown ({exc})"


def _miner_command(
    data: dict[str, Path],
    model_dir: Path,
    output_path: Path,
    *,
    k: int,
    n: int,
    limit: int,
    dry_run: bool,
) -> list[str]:
    """Build the miner command line for the container run."""
    command = [
        "python",
        "scripts/mine_negatives_dense.py",
        "--input",
        str(data["train.jsonl"]),
        "--output",
        str(output_path),
        "--model",
        str(model_dir),
        "--device",
        "cuda",
        "--k",
        str(k),
        "--n",
        str(n),
        "--negative-scope",
        NEGATIVE_SCOPE,
        "--exclude-positives-from",
        str(data["dev.jsonl"]),
        "--exclude-positives-from",
        str(data["test.jsonl"]),
        "--doc-batch",
        str(DOC_BATCH),
        "--query-batch",
        str(QUERY_BATCH),
    ]
    if limit > 0:
        command += ["--limit", str(limit)]
    if dry_run:
        command.append("--dry-run")
    return command


def _run_miner(command: list[str]) -> int:
    """Run the miner and stream its output into the Modal logs."""
    print(f"[mine] {shlex.join(command)}", flush=True)
    proc = subprocess.Popen(
        command,
        cwd=str(REPO_DIR),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    if proc.stdout is not None:
        for line in proc.stdout:
            print(line.rstrip("\n"), flush=True)
    return proc.wait()


def _push(push_repo: str, mined_path: Path, report_path: Path) -> None:
    """Upload the mined rows and the mining report to a private dataset repo."""
    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(push_repo, repo_type="dataset", private=True, exist_ok=True)
    try:
        api.update_repo(push_repo, repo_type="dataset", private=True)
    except Exception as exc:  # noqa: BLE001 - visibility restatement is best effort
        print(f"[push] could not restate private visibility ({exc})", flush=True)
    for upload in (mined_path, report_path):
        api.upload_file(
            path_or_fileobj=str(upload),
            path_in_repo=upload.name,
            repo_id=push_repo,
            repo_type="dataset",
        )
        print(f"[push] {upload.name} -> {push_repo}", flush=True)


def _mine(
    model_repo: str,
    dataset_repo: str,
    push_repo: str,
    limit: int,
    k: int,
    n: int,
    dry_run: bool,
    push: bool,
    hf_token: str | None,
) -> dict[str, Any]:
    """Download the inputs, mine the negatives, report and optionally push."""
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    model_dir = _download_model(model_repo)
    data = _download_dataset(dataset_repo)
    output_path = OUT_DIR / MINED_NAME
    report_path = OUT_DIR / REPORT_NAME

    config = {
        "model_repo": model_repo,
        "dataset_repo": dataset_repo,
        "input": str(data["train.jsonl"]),
        "output": str(output_path),
        "k": k,
        "n": n,
        "negative_scope": NEGATIVE_SCOPE,
        "exclude_positives_from": [str(data["dev.jsonl"]), str(data["test.jsonl"])],
        "doc_batch": DOC_BATCH,
        "query_batch": QUERY_BATCH,
        "limit": limit,
        "dry_run": dry_run,
    }
    (OUT_DIR / CONFIG_NAME).write_text(json.dumps(config, indent=2))

    started = time.monotonic()
    returncode = _run_miner(
        _miner_command(
            data,
            model_dir,
            output_path,
            k=k,
            n=n,
            limit=limit,
            dry_run=dry_run,
        )
    )
    elapsed = time.monotonic() - started
    if returncode != 0:
        raise RuntimeError(f"miner failed with exit code {returncode}")

    rows_in_file = _count_rows(data["train.jsonl"])
    rows_in = min(rows_in_file, limit) if limit > 0 else rows_in_file
    stats = (
        _negatives_stats(output_path)
        if output_path.is_file()
        else {"rows": 0, "total_negatives": 0, "min": 0, "mean": 0.0, "max": 0}
    )

    report: dict[str, Any] = {
        "rows_in": rows_in,
        "rows_in_file": rows_in_file,
        "rows_out": stats["rows"],
        "negatives_per_row": {
            "min": stats["min"],
            "mean": stats["mean"],
            "max": stats["max"],
            "total": stats["total_negatives"],
        },
        "elapsed_seconds": round(elapsed, 3),
        "gpu_name": _gpu_name(),
        "dry_run": dry_run,
        "config": config,
    }

    will_push = push and not dry_run
    if will_push:
        report["pushed_to"] = push_repo
        report["url"] = f"https://huggingface.co/datasets/{push_repo}"
    report_path.write_text(json.dumps(report, indent=2))
    if will_push:
        _push(push_repo, output_path, report_path)
    print(f"[report] {report_path}", flush=True)
    return report


if modal is not None:

    def _hf_secret() -> modal.Secret | None:
        """Resolve the optional Hugging Face secret without failing when it is absent.

        The secret is optional by design: an unconfigured workspace must not
        break the run, so the caller falls back to the ``HF_TOKEN`` passthrough.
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

    image = (
        modal.Image.debian_slim(python_version="3.12")
        .apt_install("git", "ca-certificates")
        .run_commands("pip install --no-cache-dir uv")
        .run_commands(_repo_sync_command(REPO_REF))
        .run_commands(
            f"cd {REPO_DIR} && uv pip install --system --break-system-packages -e . "
            '"transformers>=5.24.1,<6" "sentence-transformers>=5.1,<6" '
            '"torch>=2.5" accelerate huggingface_hub pyarrow'
        )
        # The kernels package swaps LFM3 conv layers for a fused kernel whose
        # forward signature does not match, which aborts model loading.
        .run_commands("pip uninstall -y kernels || true")
        .env(
            {
                "HF_HOME": "/content/hf",
                "PYTHONUNBUFFERED": "1",
                "TRANSFORMERS_USE_KERNELS": "false",
                "KERNELS_DISABLE": "1",
                "TOKENIZERS_PARALLELISM": "false",
                "LFM3_REPO_REF": REPO_REF,
            }
        )
    )

    app = modal.App("lfm3-mine")

    @app.function(image=image, gpu="L4", timeout=TIMEOUT_SECONDS, secrets=HF_SECRETS)
    def run_l4(
        model_repo: str,
        dataset_repo: str,
        push_repo: str,
        limit: int,
        k: int,
        n: int,
        dry_run: bool,
        push: bool,
        hf_token: str | None,
    ) -> dict[str, Any]:
        return _mine(
            model_repo,
            dataset_repo,
            push_repo,
            limit,
            k,
            n,
            dry_run,
            push,
            hf_token,
        )

    @app.function(image=image, gpu="L40S", timeout=TIMEOUT_SECONDS, secrets=HF_SECRETS)
    def run_l40s(
        model_repo: str,
        dataset_repo: str,
        push_repo: str,
        limit: int,
        k: int,
        n: int,
        dry_run: bool,
        push: bool,
        hf_token: str | None,
    ) -> dict[str, Any]:
        return _mine(
            model_repo,
            dataset_repo,
            push_repo,
            limit,
            k,
            n,
            dry_run,
            push,
            hf_token,
        )

    @app.function(image=image, gpu="A100", timeout=TIMEOUT_SECONDS, secrets=HF_SECRETS)
    def run_a100(
        model_repo: str,
        dataset_repo: str,
        push_repo: str,
        limit: int,
        k: int,
        n: int,
        dry_run: bool,
        push: bool,
        hf_token: str | None,
    ) -> dict[str, Any]:
        return _mine(
            model_repo,
            dataset_repo,
            push_repo,
            limit,
            k,
            n,
            dry_run,
            push,
            hf_token,
        )

    @app.local_entrypoint()
    def main(
        gpu: GpuChoice = DEFAULT_GPU,
        limit: int = 0,
        k: int = DEFAULT_K,
        n: int = DEFAULT_N,
        model_repo: str = DEFAULT_MODEL_REPO,
        dataset_repo: str = DEFAULT_DATASET_REPO,
        push_repo: str = DEFAULT_PUSH_REPO,
        push: bool = True,
        dry_run: bool = False,
    ) -> None:
        """Mine hard negatives on one GPU. Use --limit 2000 --dry-run for a smoke run.

        Pass --no-push to keep the mined rows inside the container. The Hugging
        Face token is read from the host environment and passed through, so it
        never appears in the command line.
        """
        runners = {"L4": run_l4, "L40S": run_l40s, "A100": run_a100}
        if gpu not in runners:
            raise SystemExit(f"unsupported gpu {gpu!r}; choose one of {sorted(runners)}")
        hf_token = os.environ.get("HF_TOKEN") or None
        result = runners[gpu].remote(
            model_repo=model_repo,
            dataset_repo=dataset_repo,
            push_repo=push_repo,
            limit=limit,
            k=k,
            n=n,
            dry_run=dry_run,
            push=push,
            hf_token=hf_token,
        )
        print("=" * 72)
        print(json.dumps(result, indent=2))
        print("=" * 72)

"""Train one sweep arm from the base model and score it as it goes.

Needs: ``colab`` staged files under /content/embed-hard (repo.tar.gz, hf_token,
wandb_key). Replaces: hand-built configs and reading a run's log after the fact
to learn whether one arm beat another. Evaluation runs on a fixed dev slice
every ``--validate-every`` steps, goes to W&B under one group, and is pushed to
``results/<group>/<arm>.json`` on the Hub.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time
from datetime import datetime, timezone

ROOT = pathlib.Path("/content")
STAGED = ROOT / "embed-hard"
WORK = ROOT / "sweep"


def validation_history(stdout: str) -> list[dict]:
    """The validation records a run printed, in order."""
    history = []
    for line in stdout.splitlines():
        line = line.strip()
        if not line.startswith("{") or '"validation_at_step"' not in line:
            continue
        try:
            history.append(json.loads(line))
        except ValueError:
            continue
    return history


def run(argv: list[str], **kwargs) -> subprocess.CompletedProcess:
    print("+", " ".join(str(a) for a in argv)[:200], flush=True)
    return subprocess.run([str(a) for a in argv], **kwargs)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", required=True)
    parser.add_argument("--batch", type=int, required=True)
    parser.add_argument("--accum", type=int, required=True)
    parser.add_argument("--precision", default="bf16")
    parser.add_argument("--train-modules", default="all")
    parser.add_argument("--lora-r", type=int, default=0)
    parser.add_argument("--max-negatives", type=int, default=0)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--validate-every", type=int, default=50)
    parser.add_argument("--validation-rows", type=int, default=2000)
    parser.add_argument("--dataset-repo", default="RESMP-DEV/lfm3-embed-mix-v3")
    parser.add_argument("--resume-repo", default="RESMP-DEV/LFM3-1.7B-Embed-colab")
    parser.add_argument("--results-repo", default="RESMP-DEV/lfm3-embed-sweep")
    parser.add_argument("--wandb-group", default="lfm3-embed-sweep-v1")
    parser.add_argument("--torchao", action="store_true")
    args = parser.parse_args()

    out = WORK / args.arm
    data = WORK / "data"
    out.mkdir(parents=True, exist_ok=True)
    data.mkdir(parents=True, exist_ok=True)
    os.environ["HF_TOKEN"] = (STAGED / "hf_token").read_text().strip()
    os.environ["WANDB_API_KEY"] = (STAGED / "wandb_key").read_text().strip()
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with tarfile.open(STAGED / "repo.tar.gz") as archive:
        archive.extractall(ROOT / "repo")
    run(
        [sys.executable, "-m", "pip", "install", "-q", "-e", str(ROOT / "repo") + "[train]"],
        check=True,
    )
    run([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], check=True)
    if args.torchao:
        run([sys.executable, "-m", "pip", "install", "-q", "torchao"], check=True)
    from huggingface_hub import HfApi, hf_hub_download, snapshot_download

    api = HfApi()
    negatives = hf_hub_download(
        args.resume_repo, "mined/train.mined.128000r.jsonl", repo_type="model"
    )
    dev = pathlib.Path(hf_hub_download(args.dataset_repo, "dev.jsonl", repo_type="dataset"))
    rows = dev.read_text(encoding="utf-8").splitlines()
    stride = max(1, len(rows) // args.validation_rows)
    validation = data / f"validation-{args.validation_rows}.jsonl"
    validation.write_text(
        "\n".join(rows[::stride][: args.validation_rows]) + "\n", encoding="utf-8"
    )
    packaged = ROOT / "LFM3-1.7B-Base-st"
    if not (packaged / "modules.json").is_file():
        run(
            [
                sys.executable,
                ROOT / "repo/scripts/package_lfm3_st.py",
                # The packaging script takes a local snapshot directory, not a repo id.
                snapshot_download("LiquidAI/LFM3-1.7B-Base"),
                packaged,
                "2048",
                "--force",
            ],
            check=True,
        )
    config = {
        "model_id": str(packaged),
        "model_revision": "main",
        "max_length": 512,
        "batch_size": args.batch,
        "gradient_accumulation_steps": args.accum,
        "learning_rate": args.lr,
        "weight_decay": 0.1,
        "warmup_ratio": 0.1,
        "epochs": 1,
        "temperature": 0.05,
        "seed": 42,
        "max_steps": args.steps,
        "log_every_steps": 1,
        "precision": args.precision,
        "checkpoint_every_steps": 0,
        "validate_every_steps": args.validate_every,
        "gradient_checkpointing": True,
        "optimizer": "adamw8bit",
        "train_modules": args.train_modules,
        "lora_r": args.lora_r,
        "lora_alpha": 2 * args.lora_r,
        "max_negatives": args.max_negatives,
    }
    config_path = out / "config.toml"

    def value(item):
        return (
            json.dumps(item)
            if isinstance(item, str)
            else str(item).lower()
            if isinstance(item, bool)
            else str(item)
        )

    config_path.write_text(
        "\n".join(f"{key} = {value(item)}" for key, item in config.items()) + "\n"
    )
    started = time.monotonic()
    proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "lfm25_embedding_trainer.cli",
            "train",
            negatives,
            "--config",
            config_path,
            "--output",
            out / "model",
            "--validation-pairs",
            validation,
            "--wandb-mode",
            "online",
            "--wandb-project",
            "lfm3-embed-sweep",
            "--wandb-group",
            args.wandb_group,
            "--wandb-run-name",
            args.arm,
        ],
        capture_output=True,
        text=True,
    )
    stdout = proc.stdout
    (out / "run.log").write_text(stdout + "\n--- stderr ---\n" + proc.stderr)
    progress = out / "model" / "training_progress.json"
    final = json.loads(progress.read_text()) if progress.is_file() else {}
    result = {
        "arm": args.arm,
        "group": args.wandb_group,
        "config": config,
        "rc": proc.returncode,
        "steps": final.get("step", 0),
        "validation": validation_history(stdout),
        "elapsed_s": round(time.monotonic() - started, 1),
        "train_seconds_per_step": round(1 / final["train/steps_per_second"], 2)
        if final.get("train/steps_per_second")
        else None,
        "recorded_at": datetime.now(timezone.utc).isoformat()  # noqa: UP017,
    }
    if proc.returncode:
        result["error"] = (proc.stderr or stdout)[-800:]
    payload = out / "result.json"
    payload.write_text(json.dumps(result, indent=2))
    print(
        "ARM-RESULT",
        json.dumps(
            {k: result[k] for k in ("arm", "rc", "steps", "train_seconds_per_step", "elapsed_s")}
        ),
        flush=True,
    )
    api.create_repo(args.results_repo, repo_type="model", private=True, exist_ok=True)
    api.upload_folder(
        repo_id=args.results_repo,
        folder_path=str(out),
        path_in_repo=f"results/{args.wandb_group}/{args.arm}",
        commit_message=f"{args.arm}: rc {proc.returncode}",
    )
    print("RESULT-PUSHED", f"results/{args.wandb_group}/{args.arm}", flush=True)
    return proc.returncode


if __name__ == "__main__":
    raise SystemExit(main())

"""Small Modal jobs on the state of a hard-negative run.

Replaces: reading a failed run's log and guessing why it died. ``evaluate``
scores a saved checkpoint on the full dev and test splits in its own process.
``probe`` trains a few dozen steps at the run's real batch size across
validation and checkpoint boundaries and logs memory around each, so an
out-of-memory failure has a measured cause before anything is relaunched.

    modal run deploy/modal_embed_probe.py --repo-ref lfm3-embed-hard-run \\
        --mode evaluate --prefix step500
    modal run deploy/modal_embed_probe.py --repo-ref lfm3-embed-hard-run \\
        --mode probe --name a --steps 36 --validate-every 12 --checkpoint-every 12
"""

import importlib.util
import json
import subprocess
import sys
import tomllib
from pathlib import Path
from typing import Any

import modal


def _load_modal_train() -> Any:
    """Load ``deploy/modal_train.py`` from the image checkout, or beside this file."""
    checkout = Path("/root/repo/deploy/modal_train.py")
    source = checkout if checkout.is_file() else Path(__file__).with_name("modal_train.py")
    spec = importlib.util.spec_from_file_location("lfm25_modal_train", source)
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


modal_train = _load_modal_train()

REPO_DIR = modal_train.REPO_DIR
PACKAGED = modal_train.PACKAGED
DATA_DIR = modal_train.DATA_DIR
CONFIG_RUNTIME = modal_train.CONFIG_RUNTIME
HF_SECRETS = modal_train.HF_SECRETS
VOLUMES = modal_train.VOLUMES
_sync_repo = modal_train._sync_repo
_download_base = modal_train._download_base

CONFIG_SOURCE = "configs/lfm3-embed.toml"
MINED_NAME = "train.mined.128000r.jsonl"
VALIDATION_NAME = "dev-validation-300.jsonl"

# Runs the trainer's own CLI with memory logged at every optimizer step and
# on both sides of a validation and of a checkpoint save.
WRAPPER = """import json, runpy, sys
import torch
import lfm25_embedding_trainer.evaluation as evaluation
import lfm25_embedding_trainer.modeling as modeling


def _mem(where):
    free, _total = torch.cuda.mem_get_info()
    print(json.dumps({"probe": where,
                      "allocated_gib": round(torch.cuda.memory_allocated() / 2**30, 2),
                      "reserved_gib": round(torch.cuda.memory_reserved() / 2**30, 2),
                      "free_gib": round(free / 2**30, 2)}), flush=True)


_original_evaluate = evaluation.evaluate


def evaluate(encoder, pairs, *args, **kwargs):
    _mem("before_validation")
    result = _original_evaluate(encoder, pairs, *args, **kwargs)
    _mem("after_validation")
    return result


evaluation.evaluate = evaluate

_original_encode = modeling.EmbeddingEncoder.encode_torch


def encode_torch(self, texts, max_length=512, *args, **kwargs):
    model = self.model
    longest = max(len(item) for item in texts)
    print(
        json.dumps(
            {
                "probe": "encode",
                "n": len(texts),
                "max_chars": longest,
                "max_length": max_length,
                "max_seq_length": model.max_seq_length,
                "training": bool(model.training),
                "grad_enabled": torch.is_grad_enabled(),
                "gradient_checkpointing": getattr(model, "gradient_checkpointing", None),
            }
        ),
        flush=True,
    )
    return _original_encode(self, texts, max_length, *args, **kwargs)


modeling.EmbeddingEncoder.encode_torch = encode_torch

_original_clip = torch.nn.utils.clip_grad_norm_


def clip(*args, **kwargs):
    result = _original_clip(*args, **kwargs)
    _mem("step")
    return result


torch.nn.utils.clip_grad_norm_ = clip

_original_save = modeling.EmbeddingEncoder.save


def save(self, *args, **kwargs):
    result = _original_save(self, *args, **kwargs)
    _mem("after_checkpoint")
    return result


modeling.EmbeddingEncoder.save = save

runpy.run_module("lfm25_embedding_trainer.cli", run_name="__main__")
"""

app = modal.App("lfm3-embed-probe", image=modal_train.image)


def _prepare() -> None:
    """Package the base checkpoint the way the run's prepare stage does.

    The packaged directory lives in the container, not on a volume, so every
    job rebuilds it.
    """
    if not (PACKAGED / "modules.json").exists():
        modal_train._run(
            [
                "python",
                "scripts/package_lfm3_st.py",
                str(modal_train.BASE_SNAPSHOT),
                str(PACKAGED),
                modal_train.EMBEDDING_DIMENSION,
                "--force",
            ]
        )
    modal_train._disable_kernels(PACKAGED)


def _stream(command: list[str], log_path: Path) -> int:
    """Run one command with its output streamed and appended to a log file."""
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("a", encoding="utf-8") as log:
        process = subprocess.Popen(
            command,
            cwd=REPO_DIR,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert process.stdout is not None
        for line in process.stdout:
            sys.stdout.write(line)
            log.write(line)
        sys.stdout.flush()
        return process.wait()


@app.function(
    image=modal_train.image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes=VOLUMES,
    secrets=HF_SECRETS,
)
def evaluate(
    repo_ref: str, run_name: str, checkpoint: str, prefix: str, batch_size: int = 64
) -> dict:
    """Score one checkpoint on the full dev and test splits."""
    _sync_repo(repo_ref)
    run_dir = DATA_DIR / "runs" / run_name
    result: dict[str, Any] = {"checkpoint": checkpoint}
    for split in ("dev", "test"):
        target = run_dir / f"{prefix}-{split}.json"
        code = _stream(
            [
                sys.executable,
                "-m",
                "lfm25_embedding_trainer.evaluation",
                "--model",
                checkpoint,
                "--pairs",
                str(DATA_DIR / f"{split}.jsonl"),
                "--output",
                str(target),
                "--batch-size",
                str(batch_size),
            ],
            run_dir / "logs" / f"{prefix}-{split}.log",
        )
        result[split] = {
            "code": code,
            "metrics": json.loads(target.read_text()) if target.is_file() else None,
        }
    (run_dir / f"{prefix}-eval.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


@app.function(
    image=modal_train.image,
    gpu="L40S",
    timeout=6 * 60 * 60,
    volumes=VOLUMES,
    secrets=HF_SECRETS,
)
def probe(repo_ref: str, name: str, steps: int, validate_every: int, checkpoint_every: int) -> dict:
    """Train a few dozen steps at the run's real batch size with memory logged."""
    import tomli_w

    _sync_repo(repo_ref)
    _download_base()
    _prepare()
    mined = DATA_DIR / MINED_NAME
    validation = DATA_DIR / VALIDATION_NAME
    for path in (mined, validation):
        if not path.is_file():
            raise RuntimeError(f"missing {path}")
    config = tomllib.loads((REPO_DIR / CONFIG_SOURCE).read_text())
    config.update(
        model_id=str(PACKAGED),
        max_steps=steps,
        batch_size=8,
        gradient_accumulation_steps=4,
        validate_every_steps=validate_every,
        checkpoint_every_steps=checkpoint_every,
        gradient_checkpointing=True,
    )
    CONFIG_RUNTIME.write_text(tomli_w.dumps(config))
    out_dir = DATA_DIR / "runs" / f"probe-{name}"
    out_dir.mkdir(parents=True, exist_ok=True)
    wrapper = out_dir / "wrap.py"
    wrapper.write_text(WRAPPER)
    code = _stream(
        [
            sys.executable,
            str(wrapper),
            "train",
            str(mined),
            "--config",
            str(CONFIG_RUNTIME),
            "--output",
            str(out_dir / "model"),
            *(["--validation-pairs", str(validation)] if validate_every > 0 else []),
        ],
        out_dir / "logs" / "train.log",
    )
    log = (out_dir / "logs" / "train.log").read_text(errors="replace").splitlines()
    memory = [line for line in log if '"probe"' in line]
    encodes = [line for line in memory if '"probe": "encode"' in line]
    changing = [
        line for i, line in enumerate(encodes) if i == 0 or line[30:] != encodes[i - 1][30:]
    ]
    return {
        "code": code,
        "memory": [line for line in memory if '"probe": "encode"' not in line][-60:],
        "encode_flag_changes": changing[-24:],
        "tail": [line[:200] for line in log[-10:]],
    }


@app.local_entrypoint()
def main(
    mode: str = "evaluate",
    repo_ref: str = "",
    run_name: str = "mixv3-hard-128000",
    checkpoint: str = "",
    prefix: str = "step500",
    name: str = "a",
    steps: int = 36,
    validate_every: int = 12,
    checkpoint_every: int = 12,
) -> None:
    ref = repo_ref or modal_train.REPO_REF
    if mode == "evaluate":
        result = evaluate.remote(
            ref,
            run_name,
            checkpoint or str(DATA_DIR / "runs" / run_name / "model-checkpoint"),
            prefix,
        )
    elif mode == "probe":
        result = probe.remote(ref, name, steps, validate_every, checkpoint_every)
    else:
        raise SystemExit("mode must be evaluate or probe")
    print(json.dumps(result, indent=2)[:12000])

"""One full hard-negative embedding run on Modal: baseline, mine, train, eval, push.

Full run (one epoch over all 315,788 training rows, L40S):

    modal run deploy/modal_embed_hard.py \
        --push-repo RESMP-DEV/LFM3-1.7B-Embed-hard-full

Cheap smoke, L4, nothing uploaded:

    modal run deploy/modal_embed_hard.py --smoke

The image, volumes, secrets, base packaging and push helper are reused from
``deploy/modal_train.py`` by loading it from its file path (deploy has no
package ``__init__``). Nothing here imports ``torch``; the trainer and miner run
as subprocesses inside the container. This module is also the only file allowed
to import ``modal`` at import time.
"""

from __future__ import annotations

import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import modal


def _load_modal_train() -> Any:
    """Load ``deploy/modal_train.py`` from the image checkout, or beside this file.

    Modal ships only the entrypoint file into the container, so the sibling is
    not beside it there; the image bakes a full repository checkout instead.
    """
    checkout = Path("/root/repo/deploy/modal_train.py")
    source = checkout if checkout.is_file() else Path(__file__).with_name("modal_train.py")
    spec = importlib.util.spec_from_file_location("lfm25_modal_train", source)
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


modal_train = _load_modal_train()

REPO_REF = modal_train.REPO_REF
REPO_DIR = modal_train.REPO_DIR
PACKAGED = modal_train.PACKAGED
OUT_DIR = modal_train.OUT_DIR
DATA_DIR = modal_train.DATA_DIR
HF_SECRETS = modal_train.HF_SECRETS
VOLUMES = modal_train.VOLUMES
DEFAULT_DATASET_REPO = modal_train.DEFAULT_DATASET_REPO
_run = modal_train._run
_sync_repo = modal_train._sync_repo
_download_base = modal_train._download_base
_download_dataset = modal_train._download_dataset
_disable_kernels = modal_train._disable_kernels
_push_model = modal_train._push_model

MINED_SMOKE_NAME = "train.mined.smoke.jsonl"
MINING_REPORT_NAME = "mining-report.json"
RECEIPT_NAME = "run-receipt.json"
TRAIN_PROGRESS_NAME = "training_progress.json"
VALIDATION_PER_SOURCE = 300

app = modal.App("lfm3-embed-hard", image=modal_train.image)


def _logged(command: list[str], log_path: Path) -> None:
    """Run one long stage with its output streamed and copied to a log file.

    ``_run`` captures output and shows it only on failure, which leaves a
    ten-hour training stage invisible until it ends. This streams every line
    to the container log and appends it to a file on the persistent volume.
    """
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
            sys.stdout.flush()
            log.write(line)
            log.flush()
        code = process.wait()
    if code != 0:
        raise RuntimeError(f"command failed ({code}): {command[:3]}... log: {log_path}")


def _commit_volume() -> None:
    """Persist the run directory so a checkpoint survives a container loss."""
    try:
        modal.Volume.from_name("lfm3-embed-data").commit()
    except Exception as exc:  # background commits still cover the files
        print(f"[volume] commit skipped ({exc})", flush=True)


def _stage(name: str, timings: dict[str, float]) -> None:
    print(f"[stage] {name}", flush=True)
    timings[f"_started_{name}"] = time.monotonic()


def _finish(name: str, timings: dict[str, float]) -> None:
    started = timings.get(f"_started_{name}")
    if started is not None:
        timings[name] = round(time.monotonic() - started, 3)


def _count_rows(path: Path) -> int:
    rows = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                rows += 1
    return rows


def _negatives_stats(path: Path) -> dict[str, Any]:
    rows = 0
    total = 0
    minimum = 0
    maximum = 0
    with path.open(encoding="utf-8") as handle:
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
        "rows_out": rows,
        "negatives_total": total,
        "negatives_min": minimum,
        "negatives_max": maximum,
    }


def _read_json(path: Path) -> Any:
    return json.loads(path.read_text()) if path.is_file() else None


def _download_retriever(retriever_repo: str) -> Path:
    """Pull the mining retriever checkpoint into the data volume once."""
    target = DATA_DIR / "retriever"
    if (target / "model.safetensors").exists() or (target / "modules.json").exists():
        print(f"[mine] retriever cached at {target}")
    else:
        from huggingface_hub import snapshot_download

        print(f"[mine] downloading retriever {retriever_repo}")
        snapshot_download(retriever_repo, local_dir=str(target))
        _disable_kernels(target)
    return target


def _write_mining_report(mined_path: Path, expected_rows: int, limit: int, out_dir: Path) -> Path:
    stats = _negatives_stats(mined_path)
    report = {
        "output": str(mined_path),
        "expected_train_rows": expected_rows,
        "limit": limit,
        **stats,
    }
    report_path = out_dir / MINING_REPORT_NAME
    report_path.write_text(json.dumps(report, indent=2) + "\n")
    return report_path


def _push_artifacts(push_repo: str, model_dir: Path, artifacts: list[Path]) -> None:
    """Upload the model folder through _push_model, then every artifact by name."""
    first = next((a for a in artifacts if a.is_file()), None)
    _push_model(push_repo, model_dir, first)
    if first is None:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(push_repo, repo_type="model", private=True, exist_ok=True)
    remaining = [a for a in artifacts if a.is_file() and a != first]
    if not remaining:
        return
    from huggingface_hub import HfApi

    api = HfApi()
    for artifact in remaining:
        api.upload_file(
            path_or_fileobj=str(artifact),
            path_in_repo=artifact.name,
            repo_id=push_repo,
            repo_type="model",
        )
        print(f"[push] {artifact.name} -> {push_repo}")


def _run_pipeline(
    repo_ref: str = REPO_REF,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    retriever_repo: str = "RESMP-DEV/LFM3-1.7B-Embed-mixv2-2000steps",
    run_name: str = "mixv2-hard-1ep",
    mine_limit: int = 0,
    max_steps: int = 0,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    checkpoint_every_steps: int = 500,
    validate_every_steps: int = 500,
    validation_per_source: int = VALIDATION_PER_SOURCE,
    train_rows: int = 0,
    eval_batch_size: int = 64,
    eval_rows: int = 0,
    push_repo: str | None = None,
    hf_token: str | None = None,
) -> dict:
    """Execute baseline, mining, training, evaluation and the receipt in order.

    Everything the run produces is written under the data volume, so a rolling
    checkpoint and the stage logs survive the container. The token is placed in
    the environment and never printed.
    """
    timings: dict[str, Any] = {}
    run_started = time.time()
    if hf_token:
        os.environ["HF_TOKEN"] = hf_token
    run_dir = DATA_DIR / "runs" / run_name
    logs = run_dir / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    _stage("prepare", timings)
    _sync_repo(repo_ref)
    _download_base()
    if not (PACKAGED / "modules.json").exists():
        _run(
            [
                "python",
                "scripts/package_lfm3_st.py",
                str(modal_train.BASE_SNAPSHOT),
                str(PACKAGED),
                modal_train.EMBEDDING_DIMENSION,
                "--force",
            ]
        )
    _disable_kernels(PACKAGED)
    _finish("prepare", timings)

    # run_plan lives in the checked-out branch, so it can only be imported
    # after _sync_repo; the container's image install predates this module.
    from lfm25_embedding_trainer.run_plan import (
        build_plan,
        mined_cache_complete,
        sample_rows,
        slice_jsonl,
    )

    _stage("download-data", timings)
    # The data volume caches train/dev/test by file name alone, so a change of
    # dataset would silently reuse the previous split. A marker holding the
    # dataset id invalidates the cache, the subsets and the mined negatives.
    marker = DATA_DIR / ".dataset-source"
    if not marker.is_file() or marker.read_text() != f"{dataset_repo}\n":
        for name in modal_train.DATASET_FILES:
            (DATA_DIR / name).unlink(missing_ok=True)
        for stale in DATA_DIR.glob("train.subset-*"):
            stale.unlink()
        for stale in DATA_DIR.glob("train.mined.*.jsonl"):
            stale.unlink()
        marker.write_text(f"{dataset_repo}\n")
        print(f"[data] cache reset for {dataset_repo}")
    data = _download_dataset(dataset_repo)
    _finish("download-data", timings)

    # A full 321,876-row epoch with seven hard negatives per row is over a day
    # on one GPU, so a bounded run trains on a seeded uniform sample and is
    # still evaluated on the complete dev and test splits.
    training_file = data["train.jsonl"]
    if train_rows > 0:
        training_file = DATA_DIR / f"train.subset-{train_rows}-seed42.jsonl"
        if not training_file.is_file():
            sample_rows(data["train.jsonl"], training_file, train_rows, 42)
        print(f"[data] training subset {training_file}")
    rows = _count_rows(training_file)
    if train_rows > 0 and rows != train_rows:
        raise RuntimeError(f"subset {training_file} holds {rows} rows, expected {train_rows}")

    _stage("validation-sample", timings)
    validation = DATA_DIR / f"dev-validation-{validation_per_source}.jsonl"
    if not validation.is_file():
        _run(
            [
                "lfm25-embed",
                "sample",
                str(data["dev.jsonl"]),
                "--output",
                str(validation),
                "--per-source",
                str(validation_per_source),
            ]
        )
    _finish("validation-sample", timings)

    plan = build_plan(
        rows,
        batch_size,
        gradient_accumulation_steps,
        eval_rows=eval_rows,
        mine_limit=mine_limit,
        max_steps_override=max_steps,
        checkpoint_every_steps=checkpoint_every_steps,
        validate_every_steps=validate_every_steps,
        retriever_repo=retriever_repo,
        packaged_model=str(PACKAGED),
        out_dir=run_dir,
        validation_pairs=validation,
        train_path=training_file,
        eval_batch_size=eval_batch_size,
    )

    _stage("baseline", timings)
    # The untrained base does not change between launches of the same run, and
    # scoring it on the full splits took about 50 minutes on 2026-12-12.
    baseline_kept = eval_rows == 0 and all(
        (run_dir / f"baseline-{split}.json").is_file() for split in ("dev", "test")
    )
    if baseline_kept:
        print("[baseline] both full-split results exist, skipping")
    else:
        if eval_rows > 0:
            for split in ("dev", "test"):
                slice_jsonl(data[f"{split}.jsonl"], run_dir / f"baseline-{split}.jsonl", eval_rows)
        _logged(list(plan.baseline_dev), logs / "baseline-dev.log")
        _logged(list(plan.baseline_test), logs / "baseline-test.log")
    _finish("baseline", timings)

    _stage("mine", timings)
    if mine_limit == 0 and mined_cache_complete(Path(plan.mined_path), rows):
        print(f"[mine] cached file {plan.mined_path} covers {rows} rows, skipping")
        skipped_mine = True
    else:
        _download_retriever(retriever_repo)
        _logged(list(plan.mine), logs / "mine.log")
        skipped_mine = False
    _finish("mine", timings)
    if not skipped_mine:
        _write_mining_report(Path(plan.mined_path), rows, mine_limit, run_dir)

    _stage("write-config", timings)
    import tomllib

    import tomli_w

    source = REPO_DIR / plan.config_source
    if not source.is_file():
        raise RuntimeError(f"config {plan.config_source!r} missing from {REPO_DIR}")
    config = tomllib.loads(source.read_text())
    config.update(plan.config_overrides)
    runtime_path = Path(plan.config_runtime)
    runtime_path.write_text(tomli_w.dumps(config))
    print(f"[config] {source} -> {runtime_path}")
    _finish("write-config", timings)

    _stage("train", timings)
    _logged(list(plan.train), logs / "train.log")
    _commit_volume()
    _finish("train", timings)

    _stage("evaluate", timings)
    _logged(list(plan.eval_dev), logs / "trained-dev.log")
    _logged(list(plan.eval_test), logs / "trained-test.log")
    _finish("evaluate", timings)

    _stage("receipt", timings)
    finished = time.time()
    head = _run(["git", "rev-parse", "HEAD"]).strip()
    stage_seconds = {k: v for k, v in timings.items() if not k.startswith("_started_")}
    receipt: dict[str, Any] = {
        "schema": "lfm3-embed-hard-run/1",
        "run_name": run_name,
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(run_started)),
        "finished_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(finished)),
        "seconds_per_stage": stage_seconds,
        "plan": plan.as_dict(),
        "runtime_config": config,
        "validation_sample_rows": _count_rows(Path(plan.validation_pairs)),
        "mining_report": _read_json(run_dir / MINING_REPORT_NAME),
        "baseline_metrics": {
            "dev": _read_json(run_dir / "baseline-dev.json"),
            "test": _read_json(run_dir / "baseline-test.json"),
        },
        "trained_metrics": {
            "dev": _read_json(run_dir / "trained-dev.json"),
            "test": _read_json(run_dir / "trained-test.json"),
        },
        "train_progress": _read_json(run_dir / "model" / TRAIN_PROGRESS_NAME),
        "train_receipt": _read_json(run_dir / "model" / "training_receipt.json"),
        "repo_ref": repo_ref,
        "repo_head": head,
        "dataset_repo": dataset_repo,
        "retriever_repo": retriever_repo,
        "push_repo": push_repo,
    }
    receipt_path = run_dir / RECEIPT_NAME
    receipt_path.write_text(json.dumps(receipt, indent=2) + "\n")
    _finish("receipt", timings)

    if push_repo:
        _stage("push", timings)
        artifacts = [
            run_dir / "baseline-dev.json",
            run_dir / "baseline-test.json",
            run_dir / MINING_REPORT_NAME,
            run_dir / "trained-dev.json",
            run_dir / "trained-test.json",
            run_dir / "model" / "training_receipt.json",
            receipt_path,
        ]
        _push_artifacts(push_repo, run_dir / "model", artifacts)
        _finish("push", timings)
    _commit_volume()

    print("--- run receipt ---")
    print(receipt_path.read_text())
    return {"receipt_path": str(receipt_path), "receipt": receipt_path.read_text()}


@app.function(
    image=modal_train.image,
    gpu="L40S",
    timeout=24 * 60 * 60,
    volumes=VOLUMES,
    secrets=HF_SECRETS,
)
def run_l40s(**kwargs: Any) -> dict:
    return _run_pipeline(**kwargs)


@app.function(image=modal_train.image, timeout=30 * 60, volumes=VOLUMES, secrets=HF_SECRETS)
def selftest(repo_ref: str = REPO_REF) -> str:
    _sync_repo(repo_ref)
    _run(["uv", "pip", "install", "--system", "--break-system-packages", "pytest"])
    out = _run(["python", "-m", "pytest", "-q", "tests/test_run_plan.py", "tests/test_training.py"])
    tail = "\n".join(out.strip().splitlines()[-20:])
    print(tail, flush=True)
    return tail


@app.local_entrypoint()
def main(
    repo_ref: str = REPO_REF,
    dataset_repo: str = DEFAULT_DATASET_REPO,
    retriever_repo: str = "RESMP-DEV/LFM3-1.7B-Embed-mixv2-2000steps",
    run_name: str = "mixv2-hard-1ep",
    mine_limit: int = 0,
    max_steps: int = 0,
    batch_size: int = 8,
    gradient_accumulation_steps: int = 4,
    checkpoint_every_steps: int = 500,
    validate_every_steps: int = 500,
    validation_per_source: int = VALIDATION_PER_SOURCE,
    train_rows: int = 0,
    eval_batch_size: int = 64,
    eval_rows: int = 0,
    push_repo: str | None = None,
    smoke: bool = False,
) -> None:
    """Launch the pipeline; smoke mode shrinks every default to a cheap probe.

    The Hugging Face token is read from the host environment and passed to the
    container; it is never placed on a command line or printed.
    """
    hf_token = os.environ.get("HF_TOKEN") or None
    if smoke:
        run_name = f"smoke-{time.strftime('%Y%m%d-%H%M%S', time.gmtime())}"
        mine_limit = 40
        max_steps = 3
        checkpoint_every_steps = 2
        validate_every_steps = 2
        eval_rows = 200
        push_repo = None
        fn = run_l40s.with_options(gpu="L4") if hasattr(run_l40s, "with_options") else run_l40s
    else:
        fn = run_l40s
    result = fn.remote(
        repo_ref=repo_ref,
        dataset_repo=dataset_repo,
        retriever_repo=retriever_repo,
        run_name=run_name,
        mine_limit=mine_limit,
        max_steps=max_steps,
        batch_size=batch_size,
        gradient_accumulation_steps=gradient_accumulation_steps,
        checkpoint_every_steps=checkpoint_every_steps,
        validate_every_steps=validate_every_steps,
        validation_per_source=validation_per_source,
        train_rows=train_rows,
        eval_batch_size=eval_batch_size,
        eval_rows=eval_rows,
        push_repo=push_repo,
        hf_token=hf_token,
    )
    print(result["receipt"])

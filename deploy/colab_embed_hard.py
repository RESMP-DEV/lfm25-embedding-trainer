#!/usr/bin/env python3
"""Run the hard-negative embedding plan on Colab in resumable chunks.

Replaces: ``deploy/colab_lfm3_train.py``, whose single unbounded run captured
ten hours of training output instead of streaming it, cloned a private GitHub
repository with no credential configured, and lost everything when Colab
reclaimed the runtime.

Two halves, one file:
  launch  (on the Mac)  pack the pinned commit, open a Colab session, upload
                        the archive and the HF token, start the run detached
  run     (on the VM)   prepare, baseline, mine, train in chunks, evaluate,
                        push
Every chunk ends at a checkpoint that carries the optimizer and step state
and is pushed to a private Hub repository, so a reclaimed runtime costs one
chunk and a new session resumes from the Hub instead of the base model.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

ROOT = pathlib.Path("/content")
REPO = ROOT / "repo"
HARD = ROOT / "l4hard"
DATA = HARD / "data"
OUT = HARD / "out"
CONFIG_SOURCE = "configs/lfm3-embed.toml"
DEFAULT_DATASET_REPO = "RESMP-DEV/lfm3-embed-mix-v3"
DEFAULT_RETRIEVER_REPO = "RESMP-DEV/LFM3-1.7B-Embed-mixv2-2000steps"
DEFAULT_HUB_REPO = "RESMP-DEV/LFM3-1.7B-Embed-colab"
BASE_MODEL = "LiquidAI/LFM3-1.7B-Base"
SEED = 42
CHECKPOINT_NAME = "model-checkpoint"
NOISE = ("FutureWarning", "causal_mask", "Loading weights", "warnings.warn")
STAGES = ("baseline", "mine", "train", "eval")


def sh(command: list[object], log_name: str) -> tuple[int, float]:
    """Run one command with its output streamed and logged, never captured."""
    OUT.mkdir(parents=True, exist_ok=True)
    print("RUN", " ".join(str(part) for part in command)[:240], flush=True)
    started = time.monotonic()
    with open(OUT / f"{log_name}.log", "a", encoding="utf-8") as handle:
        proc = subprocess.Popen(
            [str(part) for part in command],
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
            # The plan names scripts relative to the repository.
            cwd=REPO if REPO.is_dir() else None,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            handle.write(line)
            if not any(noise in line for noise in NOISE):
                sys.stdout.write(line)
        sys.stdout.flush()
        proc.wait()
    elapsed = time.monotonic() - started
    print(f"RC {proc.returncode} {round(elapsed, 1)}s {log_name}", flush=True)
    return proc.returncode, elapsed


def hf_token() -> str | None:
    value = os.environ.get("HF_TOKEN", "").strip()
    if value:
        return value
    for candidate in (ROOT / "embed-hard/hf_token", ROOT / "hf_token"):
        if candidate.is_file() and candidate.read_text().strip():
            return candidate.read_text().strip()
    return None


def login() -> None:
    token = hf_token()
    if not token:
        print("[hf] no token: the private dataset, the retriever and the push fail", flush=True)
        return
    import huggingface_hub

    huggingface_hub.login(token=token, add_to_git_credential=False)
    print("[hf] logged in", flush=True)


def unpack() -> None:
    """Extract the archive and install the trainer into the system python."""
    if not REPO.exists():
        archive = ROOT / "embed-hard/repo.tar.gz"
        if not archive.is_file():
            raise SystemExit(f"missing {archive}; use the launch half of this script")
        REPO.mkdir()
        with tarfile.open(archive) as handle:
            handle.extractall(REPO, filter="data")
    sys.path.insert(0, str(REPO / "deploy"))
    import colab_lfm3_train as staging

    staging.REPO_DIR = REPO
    staging.DATA_DIR = DATA
    staging._install_dependencies()
    # The editable install is read by new processes through a .pth file; a
    # running kernel only sees it through the path.
    sys.path.insert(0, str(REPO / "src"))


def prepare(dataset_repo: str, rows: int, optimizer: str) -> dict:
    """Install what the profile needs, then fetch the model and the data."""
    import colab_lfm3_train as staging

    staging.REPO_DIR = REPO
    staging.DATA_DIR = DATA
    if optimizer == "adamw8bit":
        # Not a dependency of the package: only a profile that names it needs it.
        sh([sys.executable, "-m", "pip", "install", "-q", "bitsandbytes"], "install-bitsandbytes")
    login()
    packaged = staging._prepare_base("embed")
    data = staging._download_dataset(dataset_repo)
    from huggingface_hub import snapshot_download

    from lfm25_embedding_trainer import run_plan

    subset = run_plan.sample_rows(
        data["train.jsonl"], DATA / f"train.subset-{rows}-seed{SEED}.jsonl", rows, SEED
    )
    retriever = DATA / "retriever"
    if not (retriever / "config.json").is_file():
        snapshot_download(DEFAULT_RETRIEVER_REPO, local_dir=str(retriever))
    print("[prepare] base", packaged, "subset", subset, flush=True)
    return {"packaged": packaged, "subset": str(subset)}


def write_runtime_config(
    plan, profile, *, chunk_steps: int, resume_from: str | None, stop_after_steps: int
) -> pathlib.Path:
    """Write the TOML one chunk trains with."""
    import tomllib

    import tomli_w

    with open(REPO / CONFIG_SOURCE, "rb") as handle:
        config = tomllib.load(handle)
    config.update(plan.config_overrides)
    config.update(
        {
            "precision": profile.precision,
            "optimizer": profile.optimizer,
            "checkpoint_every_steps": chunk_steps,
            "resume_from": resume_from,
            "stop_after_steps": stop_after_steps,
        }
    )
    # TOML has no null; an unset resume path is simply absent.
    config = {key: value for key, value in config.items() if value is not None}
    target = HARD / "lfm3-embed.runtime.toml"
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        tomli_w.dump(config, handle)
    return target


POSITION_NAME = "training-position.json"
STATE_NAME = "training-state.pt"


def local_position(checkpoint: pathlib.Path) -> dict:
    """The position file of a local checkpoint, or an empty dict."""
    position_file = checkpoint / POSITION_NAME
    if not position_file.is_file():
        return {}
    return json.loads(position_file.read_text())


def state_uploadable(checkpoint: pathlib.Path, max_state_gib: float) -> bool:
    """Whether the large state file is small enough to push every chunk.

    Full AdamW on a 1.7B model keeps two fp32 moments, about 13.6 GB, which is
    too much to upload after every chunk. The position file is always pushed,
    so such a run resumes from its weights and step with fresh moments.
    """
    state_file = checkpoint / STATE_NAME
    return state_file.is_file() and state_file.stat().st_size <= max_state_gib * 2**30


def resume_point(resume_repo: str) -> tuple[int, str | None]:
    """Where training continues: a local checkpoint, the Hub's, or the start."""
    from huggingface_hub import hf_hub_download, snapshot_download

    checkpoint = OUT / CHECKPOINT_NAME
    step = int(local_position(checkpoint).get("step", 0))
    if step > 0:
        return step, str(checkpoint)
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    try:
        progress_path = hf_hub_download(resume_repo, "progress.json", repo_type="model")
    except (EntryNotFoundError, RepositoryNotFoundError):
        print("[resume] no checkpoint on the Hub", flush=True)
        return 0, None
    try:
        progress = json.loads(pathlib.Path(progress_path).read_text())
    except ValueError:
        # A partial or stale read must not restart from step 0, which would
        # overwrite the Hub checkpoint. Read it again, and fail if it is still
        # unreadable.
        forced = hf_hub_download(
            resume_repo, "progress.json", repo_type="model", force_download=True
        )
        progress = json.loads(pathlib.Path(forced).read_text())
    step = int(progress.get("step", 0))
    if step <= 0:
        return 0, None
    snapshot_download(
        resume_repo,
        repo_type="model",
        allow_patterns=["checkpoint/*"],
        local_dir=str(OUT),
    )
    # The snapshot lands in "checkpoint"; training resumes from "model-checkpoint".
    downloaded = OUT / "checkpoint"
    if downloaded.is_dir() and not checkpoint.is_dir():
        shutil.move(str(downloaded), str(checkpoint))
    print(f"[resume] Hub checkpoint at step {step}", flush=True)
    return step, str(checkpoint)


def push_mined(resume_repo: str, mined_path: str) -> None:
    """Push the mined negatives, so a new runtime does not have to mine again."""
    from huggingface_hub import HfApi

    source = pathlib.Path(mined_path)
    if not source.is_file():
        return
    api = HfApi()
    api.create_repo(resume_repo, private=True, exist_ok=True)
    api.upload_file(
        repo_id=resume_repo,
        repo_type="model",
        path_or_fileobj=str(source),
        path_in_repo=f"mined/{source.name}",
        commit_message=f"mined negatives {source.name}",
    )
    print(f"[push] mined negatives -> {resume_repo}", flush=True)


def fetch_mined(resume_repo: str, mined_path: str) -> bool:
    """Fetch the mined negatives from the Hub; True when they are there."""
    from huggingface_hub import hf_hub_download

    target = pathlib.Path(mined_path)
    name = target.name
    try:
        fetched = hf_hub_download(resume_repo, f"mined/{name}", repo_type="model")
    except Exception as exc:  # noqa: BLE001 - any failure means it is not there
        print("[resume] no mined negatives on the Hub:", type(exc).__name__, flush=True)
        return False
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(fetched, target)
    print(f"[resume] mined negatives fetched to {target}", flush=True)
    return True


def fetch_baseline(repos: tuple[str, ...], name: str, target: pathlib.Path) -> bool:
    """Copy one baseline file from the Hub, from where this script puts them.

    Baselines are published to the root of the push repo
    (``path_in_repo=artifact.name``), and older runs wrote them under
    ``baseline/`` of the resume repo. So each repo's root is tried first, then
    its ``baseline/``, and a transient failure is retried once where it
    happened before the next place is read.

    Returns whether the file was fetched. A file that is missing, or that the
    Hub will not hand over just now, is reported and left out: this runs after
    training and evaluation have finished, and a baseline must not take the
    publication of a finished run down with it.
    """
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import EntryNotFoundError, RepositoryNotFoundError

    places = [(repo, name) for repo in repos] + [(repo, f"baseline/{name}") for repo in repos]
    last: Exception | None = None
    for repo, path_in_repo in places:
        for _attempt in range(2):
            try:
                fetched = hf_hub_download(repo, path_in_repo, repo_type="model")
                shutil.copyfile(fetched, target)
            except (EntryNotFoundError, RepositoryNotFoundError) as exc:
                # It is not there. Try the next place.
                last = exc
                break
            except Exception as exc:  # noqa: BLE001 - transient; the same place is retried
                last = exc
                print(
                    f"[baseline] {repo}/{path_in_repo} could not be fetched "
                    f"({type(exc).__name__}: {str(exc)[:200]}); retrying it once "
                    "before the next place",
                    flush=True,
                )
                continue
            print(f"[baseline] fetched {repo}/{path_in_repo} from the Hub", flush=True)
            return True
    reason = f"{type(last).__name__}: {str(last)[:200]}" if last else "no error recorded"
    print(
        f"[baseline] {name} is not available on the Hub ({reason}); "
        "publishing without it",
        flush=True,
    )
    return False


def push_checkpoint(resume_repo: str, step: int, max_state_gib: float) -> bool:
    """Push the checkpoint and its step so a new runtime can continue.

    Returns whether the Hub now holds this checkpoint. A push that fails is
    reported and the run goes on: the checkpoint is still on the VM, and the
    next chunk pushes again. A three-hour run on 2026-12-12 ended at its fourth
    push with the org's private storage limit, which cost it everything since
    its last push.

    The caller counts consecutive failures with ``push_streak``, so a Hub that
    will not take anything is noticed rather than retried for hours.
    """
    from huggingface_hub import HfApi

    checkpoint = OUT / CHECKPOINT_NAME
    with_state = state_uploadable(checkpoint, max_state_gib)
    api = HfApi()

    def attempt() -> None:
        # Both steps, in order, every time: creating the repo was outside the
        # protected region, so a revoked token or a missing repo ended the
        # run from the push.
        api.create_repo(resume_repo, private=True, exist_ok=True)
        upload_checkpoint(api, resume_repo, checkpoint, step, with_state)

    try:
        attempt()
    except Exception as exc:  # noqa: BLE001 - the run matters more than the push
        print(
            f"[push] checkpoint at step {step} failed ({type(exc).__name__}: "
            f"{str(exc)[:300]}); freeing superseded objects and retrying once",
            flush=True,
        )
        prune_superseded(resume_repo)
        try:
            attempt()
        except Exception as again:  # noqa: BLE001 - same
            print(
                f"[push] checkpoint at step {step} failed again "
                f"({type(again).__name__}: {str(again)[:300]}). It is on the VM only; "
                "training continues and the next chunk pushes again. If this "
                "runtime is lost, the run resumes from the last pushed step.",
                flush=True,
            )
            return False
    print(
        f"[push] checkpoint at step {step} -> {resume_repo} "
        f"(optimizer state {'included' if with_state else 'left on the VM: too large'})",
        flush=True,
    )
    # Every checkpoint commit stores another full copy of the weights and the
    # optimizer state. Four of them filled the org's private storage on
    # 2026-12-12 and the fourth push failed with a 400.
    prune_superseded(resume_repo)
    return True


PUSH_STREAK_LIMIT = 2


def push_streak(previous: int, pushed: bool) -> tuple[int, bool]:
    """Count failed pushes in a row. Return (the new count, whether to stop).

    Two in a row end the run on purpose. One failure is a thing that happens;
    two means the Hub is not taking anything, and nothing after that can be
    made durable, so training on only grows what a reclaimed runtime takes.
    The limit is the same evidence budget the relaunch loop uses.
    """
    if pushed:
        return 0, False
    count = previous + 1
    return count, count >= PUSH_STREAK_LIMIT


def upload_checkpoint(
    api, resume_repo: str, checkpoint: pathlib.Path, step: int, with_state: bool
) -> None:
    """Upload the checkpoint folder and then its step record."""
    api.upload_folder(
        repo_id=resume_repo,
        repo_type="model",
        folder_path=str(checkpoint),
        path_in_repo="checkpoint",
        commit_message=f"checkpoint at step {step}",
        ignore_patterns=None if with_state else [STATE_NAME],
    )
    with tempfile.TemporaryDirectory() as tmp:
        progress = pathlib.Path(tmp) / "progress.json"
        progress.write_text(json.dumps({"step": step, "pushed_at": time.time()}) + "\n")
        api.upload_file(
            repo_id=resume_repo,
            repo_type="model",
            path_or_fileobj=str(progress),
            path_in_repo="progress.json",
            commit_message=f"progress at step {step}",
        )


def prune_supported() -> bool:
    """Whether this runtime's Hub library can delete superseded LFS objects."""
    from huggingface_hub import HfApi

    return all(
        hasattr(HfApi, name)
        for name in ("list_lfs_files", "permanently_delete_lfs_files")
    )


def prune_superseded(resume_repo: str) -> float:
    """Delete checkpoint objects that ``main`` no longer points at.

    Only files under ``checkpoint/`` are ever dropped, so the mined negatives
    and the baselines cannot be touched. Returns the GiB removed, or -1 when
    the prune could not run: the checkpoint is already pushed by then, so a
    failed prune is reported and the run continues.
    """
    try:
        from huggingface_hub import HfApi
        from huggingface_hub.utils import build_hf_headers, get_session

        api = HfApi()
        listing = get_session().get(
            f"https://huggingface.co/api/models/{resume_repo}/tree/main",
            params={"recursive": "true", "expand": "true"},
            headers=build_hf_headers(token=api.token),
            timeout=60,
        )
        listing.raise_for_status()
        current = {
            (item["path"], (item.get("lfs") or {}).get("oid"))
            for item in listing.json()
        }
        drop = [
            item
            for item in api.list_lfs_files(resume_repo)
            if item.filename.startswith("checkpoint/")
            and (item.filename, item.file_oid) not in current
        ]
        if not drop:
            return 0.0
        api.permanently_delete_lfs_files(resume_repo, drop, rewrite_history=True)
    except Exception as exc:  # noqa: BLE001 - the pushed checkpoint stands
        print(
            f"[push] could not prune superseded checkpoints: {type(exc).__name__}: {exc}",
            flush=True,
        )
        return -1.0
    freed = sum(item.size for item in drop) / 2**30
    print(f"[push] pruned {len(drop)} superseded checkpoint objects, {freed:.2f} GiB", flush=True)
    return freed


def parse_stages(text: str) -> list[str]:
    stages = [part.strip() for part in text.split(",") if part.strip()]
    unknown = [stage for stage in stages if stage not in STAGES]
    if unknown or not stages:
        raise SystemExit(f"stages must come from {STAGES}, got {text!r}")
    return stages


def run(args: argparse.Namespace) -> int:
    """The VM side: prepare, baseline, mine, chunked train, evaluate, push."""
    import torch

    stages = parse_stages(args.stages)
    unpack()
    from lfm25_embedding_trainer import run_plan
    from lfm25_embedding_trainer.gpu_profiles import PROFILES, profile_for

    gpu_name = torch.cuda.get_device_name(0)
    if args.profile == "auto":
        profile = profile_for(gpu_name)
    else:
        profile = PROFILES[args.profile]
        native = torch.cuda.is_bf16_supported(including_emulation=False)
        if profile.native_bfloat16 and not native:
            raise SystemExit(f"{gpu_name} has no native bfloat16; {profile.key} needs it")
    print("GPU", gpu_name, "PROFILE", json.dumps(profile.as_dict()), flush=True)
    staged = prepare(args.dataset_repo, args.rows, profile.optimizer)
    plan = run_plan.build_plan(
        args.rows,
        profile.batch_size,
        profile.gradient_accumulation_steps,
        packaged_model=staged["packaged"],
        eval_rows=args.eval_rows,
        mine_limit=args.mine_limit,
        max_steps_override=args.train_steps,
        checkpoint_every_steps=args.chunk_steps,
        out_dir=OUT,
        data_dir=DATA,
        train_path=staged["subset"],
        retriever_repo=DEFAULT_RETRIEVER_REPO,
        eval_batch_size=profile.eval_batch_size,
    )
    print("PLAN", json.dumps(plan.as_dict())[:1600], flush=True)
    achievable = run_plan.epoch_steps(
        args.rows, profile.batch_size, profile.gradient_accumulation_steps
    )
    if args.train_steps > achievable:
        raise SystemExit(
            f"--train-steps {args.train_steps} is beyond one epoch of {args.rows} rows "
            f"at batch {profile.batch_size} x {profile.gradient_accumulation_steps}: "
            f"{achievable} steps. Raise --rows or lower --train-steps."
        )
    deadline = time.monotonic() + args.max_minutes * 60
    record: dict = {"profile": profile.as_dict(), "plan": plan.as_dict(), "stages": {}}

    if "baseline" in stages and not (OUT / "baseline-test.json").is_file():
        if args.eval_rows:
            # With a slice, the plan scores the slices; they have to exist.
            for split in ("dev", "test"):
                target = OUT / f"baseline-{split}.jsonl"
                if not target.is_file():
                    run_plan.slice_jsonl(DATA / f"{split}.jsonl", target, args.eval_rows)
        for name in ("baseline_dev", "baseline_test"):
            code, _ = sh(list(getattr(plan, name)), name)
            record["stages"][name] = code
            if code:
                return 1

    if "mine" in stages and not run_plan.mined_cache_complete(plan.mined_path, args.rows):
        code, _ = sh(list(plan.mine), "mine")
        record["stages"]["mine"] = code
        if code:
            return 1
        push_mined(args.resume_repo, plan.mined_path)

    step = 0
    push_failures = 0
    # A new runtime needs the negatives: from the Hub, or by mining again.
    missing_negatives = "train" in stages and not run_plan.mined_cache_complete(
        plan.mined_path, args.rows
    )
    if missing_negatives and not fetch_mined(args.resume_repo, plan.mined_path):
        code, _ = sh(list(plan.mine), "mine")
        if code:
            return 1
        push_mined(args.resume_repo, plan.mined_path)
    if "train" in stages:
        import huggingface_hub

        if not prune_supported():
            # Without the prune every checkpoint adds about 6.5 GiB of org
            # storage, and the run fails at a push after two more of them.
            raise SystemExit(
                f"huggingface_hub {huggingface_hub.__version__} cannot delete superseded "
                "LFS objects, so resuming through the Hub would exhaust private storage; "
                "upgrade it before launching"
            )
        print(f"[push] huggingface_hub {huggingface_hub.__version__}; prune supported", flush=True)
        step, resume_from = resume_point(args.resume_repo)
        if args.eval_rows:
            # A finished run validates once at the end: on the Colab slice, not
            # the full dev split.
            run_plan.slice_jsonl(
                DATA / "dev.jsonl", OUT / "validation-pairs.jsonl", args.eval_rows
            )
        print(f"[train] resuming from step {step} of {plan.expected_steps}", flush=True)
        seconds_per_step = None
        while step < plan.expected_steps:
            remaining = deadline - time.monotonic()
            estimate = seconds_per_step * args.chunk_steps * 1.25 if seconds_per_step else 0.0
            if seconds_per_step and not run_plan.fits_deadline(remaining, estimate):
                print(f"[train] out of time at step {step}; relaunch to continue", flush=True)
                break
            stop_after = run_plan.next_chunk_steps(step, plan.expected_steps, args.chunk_steps)
            config = write_runtime_config(
                plan,
                profile,
                chunk_steps=args.chunk_steps,
                resume_from=resume_from,
                stop_after_steps=stop_after,
            )
            argv = [
                sys.executable,
                "-m",
                "lfm25_embedding_trainer.cli",
                *plan.train[1:],
            ]
            argv[argv.index("--config") + 1] = str(config)
            if args.eval_rows and "--validation-pairs" in argv:
                position = argv.index("--validation-pairs") + 1
                argv[position] = str(OUT / "validation-pairs.jsonl")
            code, elapsed = sh(argv, f"train-{step}-{step + stop_after}")
            if code:
                return 1
            reached = int(local_position(OUT / CHECKPOINT_NAME).get("step", 0))
            if reached <= step:
                # Repeating a chunk that cannot advance would run until the deadline.
                print(
                    f"[train] the chunk from step {step} ended at {reached}; stopping "
                    "instead of repeating it",
                    flush=True,
                )
                return 1
            step = reached
            seconds_per_step = elapsed / max(1, stop_after)
            pushed = push_checkpoint(args.resume_repo, step, args.max_state_gib)
            push_failures, stop_pushing = push_streak(push_failures, pushed)
            if stop_pushing:
                print(
                    f"[push] {push_failures} checkpoints in a row could not be pushed. "
                    "Nothing after the last pushed step can be made durable, so this "
                    "run is ending on purpose instead of training on; it resumes from "
                    "the last pushed step once the Hub takes a push again.",
                    flush=True,
                )
                return 1
            resume_from = str(OUT / CHECKPOINT_NAME)
        record["stages"]["train_step"] = step
        print(f"[train] at step {step}/{plan.expected_steps}", flush=True)
        if step == 0 and plan.expected_steps > 0:
            # A run that trained nothing must not print RUN-DONE: the earlier
            # version gated the whole loop on --eval-rows and did exactly that.
            print(
                "[train] no step was trained, so this run did nothing; "
                "refusing to report success",
                flush=True,
            )
            return 1

    if "eval" in stages and step >= plan.expected_steps:
        from huggingface_hub import HfApi

        model_dir = OUT / "model"
        for split in ("dev", "test"):
            pairs = DATA / f"{split}.jsonl"
            if args.eval_rows:
                slice_file = OUT / f"{split}-pairs.jsonl"
                pairs = run_plan.slice_jsonl(pairs, slice_file, args.eval_rows)
            code, _ = sh(
                [
                    sys.executable,
                    "-m",
                    "lfm25_embedding_trainer.evaluation",
                    "--model",
                    str(model_dir),
                    "--pairs",
                    str(pairs),
                    "--output",
                    str(OUT / f"trained-{split}.json"),
                    "--batch-size",
                    str(profile.eval_batch_size),
                ],
                f"eval-{split}",
            )
            if code:
                return 1
        record["eval_rows"] = args.eval_rows
        receipt = OUT / "run-receipt.json"
        receipt.write_text(json.dumps(record, indent=2) + "\n")
        api = HfApi()
        api.create_repo(args.push_repo, private=True, exist_ok=True)
        api.upload_folder(
            repo_id=args.push_repo,
            repo_type="model",
            folder_path=str(model_dir),
            commit_message="trained model",
        )
        # A run that skipped the baseline stage still publishes it. The
        # artifacts sit on the Hub beside the checkpoints, and a fresh runtime
        # that trained straight from the mined negatives has no local copy.
        artifacts: list[pathlib.Path] = [receipt]
        for name in ("baseline-dev.json", "baseline-test.json"):
            target = OUT / name
            # Published to the push repo, resumed from the resume repo: they
            # are the same only while both keep their defaults.
            repos = tuple(dict.fromkeys((args.push_repo, args.resume_repo)))
            if target.is_file() or fetch_baseline(repos, name, target):
                artifacts.append(target)
        # Only what this run produced. A stage that was left out leaves no
        # file, and a finished run must not fail at publication for that.
        artifacts += [
            OUT / name
            for name in ("trained-dev.json", "trained-test.json")
            if (OUT / name).is_file()
        ]
        for artifact in artifacts:
            api.upload_file(
                repo_id=args.push_repo,
                repo_type="model",
                path_or_fileobj=str(artifact),
                path_in_repo=artifact.name,
                commit_message=artifact.name,
            )
        print("[push] model and receipt ->", args.push_repo, flush=True)
    print("RUN-DONE", flush=True)
    return 0


def remote_command(args: argparse.Namespace) -> list[str]:
    """What the launch half passes to ``run`` on the VM.

    One definition, so a run that is launched by hand and a run that is
    declared as a colab-run spec cannot drift apart.
    """
    return [
        "run",
        "--ref",
        args.ref,
        "--profile",
        args.profile,
        "--rows",
        str(args.rows),
        "--train-steps",
        str(args.train_steps),
        "--chunk-steps",
        str(args.chunk_steps),
        "--stages",
        args.stages,
        "--eval-rows",
        str(args.eval_rows),
        "--mine-limit",
        str(args.mine_limit),
        "--max-minutes",
        str(args.max_minutes),
        "--max-state-gib",
        str(args.max_state_gib),
        "--dataset-repo",
        args.dataset_repo,
        "--resume-repo",
        args.resume_repo,
        "--push-repo",
        args.push_repo,
    ]


def launch(args: argparse.Namespace) -> int:
    """The Mac side: pack the pinned commit and start the run detached."""
    repo = pathlib.Path(args.repo).resolve()
    ref = (
        args.ref
        or subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    )
    colab = shutil.which("colab")
    if colab is None:
        raise SystemExit("colab is not on PATH")

    def call(command: list[str]) -> int:
        print("+", " ".join(command)[:220], flush=True)
        return subprocess.call(command)

    session = args.session or f"embed-{args.gpu.lower()}-{ref[:7]}"
    with tempfile.TemporaryDirectory() as tmp:
        archive = pathlib.Path(tmp) / "repo.tar.gz"
        subprocess.run(
            ["git", "-C", str(repo), "archive", "--format=tar.gz", "-o", str(archive), ref],
            check=True,
        )
        if call([colab, "new", "--gpu", args.gpu, "-s", session]):
            return 1
        if call([colab, "upload", str(archive), "embed-hard/repo.tar.gz", "-s", session]):
            return 1
        token = pathlib.Path.home() / ".cache/huggingface/token"
        if token.is_file():
            uploaded = call([colab, "upload", str(token), "embed-hard/hf_token", "-s", session])
            if uploaded:
                return 1
        remote = remote_command(argparse.Namespace(**{**vars(args), "ref": ref}))
        return call(
            [
                colab,
                "exec",
                "-s",
                session,
                "-f",
                str(pathlib.Path(__file__).resolve()),
                "--detach",
                "--timeout",
                "0",
                "--",
                *remote,
            ]
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="mode", required=True)

    def shared(target: argparse.ArgumentParser, *, with_defaults: bool) -> None:
        target.add_argument("--rows", type=int, default=4096 if with_defaults else None)
        target.add_argument("--train-steps", type=int, default=0 if with_defaults else None)
        # 40 steps is about 48 minutes at the measured 71.6 seconds per
        # optimizer step of the L4 profile, leaving time to push the checkpoint.
        target.add_argument("--chunk-steps", type=int, default=40)
        target.add_argument("--eval-rows", type=int, default=2000)
        target.add_argument("--mine-limit", type=int, default=0)
        target.add_argument("--max-minutes", type=float, default=90.0)
        # 90 minutes rests on the observed session life with a client attached
        # (54 minutes to 2h10m on 2026-12-07); a runtime with no client was
        # reclaimed about 20 minutes after the client died on 2026-12-12.
        target.add_argument("--max-state-gib", type=float, default=4.0)
        target.add_argument("--stages", default=",".join(STAGES))
        target.add_argument("--dataset-repo", default=DEFAULT_DATASET_REPO)
        target.add_argument("--resume-repo", default=DEFAULT_HUB_REPO)
        target.add_argument("--push-repo", default=DEFAULT_HUB_REPO)

    run_parser = sub.add_parser("run", help="run on the Colab VM")
    run_parser.add_argument("--ref", required=True)
    run_parser.add_argument("--profile", default="auto", help="profile key, or auto for the GPU")
    shared(run_parser, with_defaults=False)
    run_parser.set_defaults(func=run)
    launch_parser = sub.add_parser("launch", help="start a run from the Mac")
    launch_parser.add_argument("--gpu", default="L4", choices=sorted(("L4", "T4")))
    launch_parser.add_argument("--session", default=None)
    # A cell run through `colab exec -f` has no __file__; the launch half
    # always runs as a file.
    here = (
        pathlib.Path(__file__).resolve().parents[1]
        if "__file__" in globals()
        else pathlib.Path.cwd()
    )
    launch_parser.add_argument("--repo", default=str(here))
    launch_parser.add_argument("--ref", default=None)
    launch_parser.add_argument("--profile", default="auto", help="profile key, or auto for the GPU")
    shared(launch_parser, with_defaults=True)
    launch_parser.set_defaults(func=launch)
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.chunk_steps < 1 or (args.mode == "launch" and args.train_steps < 1):
        print("--chunk-steps and --train-steps must be positive", file=sys.stderr)
        return 2
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())

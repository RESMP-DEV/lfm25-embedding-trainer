"""Declare one resumable Colab training run, and hand it to colab-run.

This script says what to run. `colab-run` (RESMP-DEV/colab-capacity) owns how:
allocation and refused runtimes, upload, detached start, waiting, reading the
progress counter, relaunch, stop and the journal. The entry arguments come from
the driver's own `remote_command`, so a declared run and a launched one are the
same run.

    python3 colab_embed_campaign.py --until-step 4000 --rows 128000 \
        --ref <commit> --dataset-repo <repo> --resume-repo <repo> --push-repo <repo> \
        --print-spec          # the declaration, as colab-run TOML
    # the same arguments, without --print-spec, run it through colab-run

It needs `colab` and `colab-run` on PATH and a Hub token, because every session
resumes from and pushes its checkpoint to the resume repo.

The commit and dataset are pinned once, at start, when they are not given:
otherwise every session would train whatever the checkout is at by then and
the driver's default dataset, while resuming a checkpoint trained on another.

This script's own loop is kept behind --legacy-loop while runs move over, and
is being retired. There is meant to be one loop.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import random
import re
import shutil
import subprocess
import sys
import tempfile
import time
import types

DRIVER = pathlib.Path(__file__).resolve().parent / "colab_embed_hard.py"
JOBS = pathlib.Path.home() / ".cache" / "colab-cli-jobs"
STEP = re.compile(r"\[train\] at step (\d+)/(\d+)")
RESUMED = re.compile(r"\[train\] resuming from step (\d+)")
OUT_OF_TIME = re.compile(r"\[train\] out of time at step (\d+)")
JOB_ID = re.compile(r"Detached job (\d+-\d+-[0-9a-f]+)")
# What `colab new` prints when the runtime was refused for capacity or because
# the account's own sessions hold the slots. A refusal is about that runtime at
# that moment, so it is retried; any other launch failure stops the loop.
REFUSAL = re.compile(
    r"outcome=(?:capacity_wait|allocation_refused)"
    r"|Backend returned HTTP (?:50[234]|412)"
    r"|Allocation refused \(precondition failed\)"
)
# The floor and ceiling colab-capacity measured for the same endpoint.
FLOOR = 60.0
CEILING = 900.0
JOURNAL_DIR = pathlib.Path.home() / ".cache" / "colab-campaign"


def text(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""


def reached_step(log: str) -> int:
    """The highest step the log proves the run reached."""
    found = [int(m.group(1)) for m in STEP.finditer(log)]
    found += [int(m.group(1)) for m in RESUMED.finditer(log)]
    found += [int(m.group(1)) for m in OUT_OF_TIME.finditer(log)]
    return max(found, default=0)


def job_status(job: str) -> tuple[str, int | None]:
    listing = subprocess.run(
        ["colab", "job", "list"], capture_output=True, text=True, check=False
    ).stdout
    for line in listing.splitlines():
        parts = line.split()
        if parts and parts[0] == job:
            if "exit" in parts:
                return "exit", int(parts[parts.index("exit") + 1])
            return (parts[2] if len(parts) > 2 else "unknown"), None
    return "unknown", None


def hub_step(resume_repo: str, attempts: int = 3, runner=None, sleep=time.sleep) -> int:
    """The step the Hub's ``progress.json`` names, or 0 when it cannot be read.

    The driver prints its step only when a session ends cleanly, so a session
    that crashed after three good checkpoints read as step 0. The Hub record
    is written by every successful push.

    A failed download is retried, because 0 is also what makes the loop stop:
    one network blip on a session that died before it wrote a log must not
    read as "the run did not advance".
    """
    runner = runner or subprocess.run
    for attempt in range(attempts):
        try:
            with tempfile.TemporaryDirectory() as tmp:
                target = pathlib.Path(tmp)
                done = runner(
                    [
                        "hf",
                        "download",
                        resume_repo,
                        "progress.json",
                        "--repo-type",
                        "model",
                        "--local-dir",
                        str(target),
                    ],
                    capture_output=True,
                    text=True,
                    check=False,
                )
                path = target / "progress.json"
                if not done.returncode and path.is_file():
                    value = json.loads(path.read_text())
                    if isinstance(value, dict):
                        return int(value.get("step", 0))
        except (OSError, AttributeError, TypeError, ValueError):
            # A missing `hf` binary, an unreadable file or a JSON document
            # that is not an object all mean "not known", which is what this
            # function returns after its retries.
            pass
        if attempt + 1 < attempts:
            sleep(5 * (attempt + 1))
    return 0


def head_ref() -> str:
    """The commit the driver's checkout is at, pinned once at start.

    This file is ``<repo>/deploy/colab_embed_campaign.py``, so the checkout
    is ``parents[1]``. Going one higher leaves it, and ``git rev-parse`` would
    then pin whatever repository, if any, contains that directory.
    """
    repo = pathlib.Path(__file__).resolve().parents[1]
    done = subprocess.run(
        ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
    )
    if done.returncode:
        raise SystemExit(f"cannot pin the run's commit: {done.stderr.strip()[:200]}")
    return done.stdout.strip()


def driver_default(name: str):
    """A default from the driver, so a relaunch passes it instead of relying
    on the driver's file being unchanged."""
    return getattr(load_driver(), name)


def launch_command(args: argparse.Namespace, session: str) -> list[str]:
    """The driver's launch argv, carrying every argument the run was started with.

    The loop used to forward neither the commit nor the dataset repo, so a
    relaunch ran the worktree head on the driver's default dataset while
    resuming a checkpoint that was trained on another one.
    """
    command = [
        sys.executable,
        str(DRIVER),
        "launch",
        "--gpu",
        args.gpu,
        "--session",
        session,
        "--rows",
        str(args.rows),
        "--train-steps",
        str(args.until_step),
        "--chunk-steps",
        str(args.chunk_steps),
        "--max-minutes",
        str(args.max_minutes),
        "--stages",
        "train,eval",
        "--eval-rows",
        str(args.eval_rows),
        "--resume-repo",
        args.resume_repo,
        "--push-repo",
        args.push_repo,
    ]
    for flag, value in (
        ("--ref", args.ref),
        ("--dataset-repo", args.dataset_repo),
        ("--profile", args.profile),
        ("--max-state-gib", args.max_state_gib),
        ("--mine-limit", args.mine_limit),
    ):
        if value is not None:
            command += [flag, str(value)]
    return command


def allocation_output(output: str) -> str:
    """Only the ``colab new`` step's own output, from a driver launch.

    The driver prints each command it runs on a line starting with ``+ ``. A
    launch that fails later, at an upload or at the start, prints its own 5xx
    too, and that is not a statement about capacity. Everything from the
    ``colab new`` line up to the next command line is the allocation's.
    """
    lines = (output or "").splitlines()
    start = next(
        (i for i, line in enumerate(lines) if line.startswith("+ ") and " new " in line),
        None,
    )
    if start is None:
        # The driver never got as far as printing the command, so there is
        # no later step whose output could be mistaken for this one's.
        return output or ""
    end = next((i for i in range(start + 1, len(lines)) if lines[i].startswith("+ ")), len(lines))
    return "\n".join(lines[start:end])


def is_allocation_refusal(output: str) -> bool:
    own = allocation_output(output)
    if "Session READY" in own:
        # It was allocated; whatever failed, it was not the allocation.
        return False
    return REFUSAL.search(own) is not None


def next_delay(refusals: int, jitter=random.random) -> float:
    """Seconds to wait before the next launch after ``refusals`` refusals in a row.

    Doubles from the floor to the ceiling with up to a quarter of jitter, so
    several loops on one machine do not retry together. There is no attempt
    cap: a refusal is a statement about capacity at that moment, and the
    launch failures that do mean "stop" are the ones not classified as one.
    """
    # The exponent is capped before it is used: FLOOR * 2**refusals overflows
    # a float after about a thousand straight refusals, and the ceiling is
    # reached long before that.
    base = min(FLOOR * 2 ** min(refusals, 8), CEILING)
    return base * (1 + 0.25 * jitter())


def journal(
    prefix: str,
    session: str,
    job: str | None,
    code: int | None,
    step: int | None,
    command: list[str],
    event: str = "finished",
) -> None:
    """Append one line per session, with the arguments it was launched with."""
    try:
        JOURNAL_DIR.mkdir(parents=True, exist_ok=True)
        path = JOURNAL_DIR / f"{prefix}.jsonl"
        with path.open("a", encoding="utf-8") as handle:
            handle.write(
                json.dumps(
                    {
                        "at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                        "event": event,
                        "session": session,
                        "job": job,
                        "exit": code,
                        "step": step,
                        "command": command,
                    }
                )
                + "\n"
            )
    except OSError as exc:
        print(f"[campaign] could not journal the session: {exc}", flush=True)


def wait_for(job: str, every_s: float) -> int | None:
    """Block until the job leaves the running state and return its exit code."""
    while True:
        waiter = subprocess.Popen(
            ["colab", "job", "wait", job],
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        while waiter.poll() is None:
            time.sleep(every_s)
        state, code = job_status(job)
        if state != "running":
            return code


def run(argv: list[str]) -> int:
    print("+", " ".join(argv)[:240], flush=True)
    return subprocess.call(argv)


RUNNER = "colab-run"
ARCHIVE_ON_VM = "embed-hard/repo.tar.gz"


def hub_token() -> pathlib.Path:
    return pathlib.Path.home() / ".cache" / "huggingface" / "token"


def load_driver():
    """The driver as a module, for the one definition of the run's arguments."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_embed_driver", DRIVER)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def toml_string(value) -> str:
    """A TOML basic string. JSON's escaping is TOML's for basic strings, and it
    covers control characters too: emitted literally, a newline in a value
    would end the string and could add keys to the spec."""
    return json.dumps(str(value), ensure_ascii=True)


def spec_text(args: argparse.Namespace) -> str:
    """The run as a colab-run spec.

    The entry arguments come from the driver's own ``remote_command``, the
    same function its launch half calls, so a declared run and a launched
    one cannot drift apart.
    """
    driver = load_driver()
    defaults = driver.parse_args(["launch", "--train-steps", "1"])

    def keep(value, fallback):
        return fallback if value is None else value

    values = types.SimpleNamespace(
        ref=args.ref,
        profile=keep(args.profile, defaults.profile),
        rows=args.rows,
        train_steps=args.until_step,
        chunk_steps=args.chunk_steps,
        stages="train,eval",
        eval_rows=args.eval_rows,
        mine_limit=keep(args.mine_limit, defaults.mine_limit),
        max_minutes=args.max_minutes,
        max_state_gib=keep(args.max_state_gib, defaults.max_state_gib),
        dataset_repo=args.dataset_repo,
        resume_repo=args.resume_repo,
        push_repo=args.push_repo,
    )
    remote = driver.remote_command(values)
    token = hub_token()
    lines = [
        "schema = 1",
        f"name = {toml_string(args.session_prefix)}",
        f"accelerator = {toml_string(args.gpu)}",
        "",
        "[source]",
        f"repo = {toml_string(DRIVER.parents[1])}",
        f"ref = {toml_string(values.ref)}",
        f"upload_as = {toml_string(ARCHIVE_ON_VM)}",
        "",
    ]
    # The driver's launch uploads the token only when there is one.
    if token.is_file():
        lines += ["[[upload]]", f"from = {toml_string(token)}", 'to = "embed-hard/hf_token"', ""]
    lines += [
        "[entry]",
        f"script = {toml_string(DRIVER)}",
        "args = [",
        *[f"    {toml_string(argument)}," for argument in remote],
        "]",
        "",
        "[progress]",
        f"repo = {toml_string(args.resume_repo)}",
        'file = "progress.json"',
        'key = "step"',
        f"target = {args.until_step}",
        "",
    ]
    return "\n".join(lines)


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--until-step", type=int, required=True)
    parser.add_argument("--rows", type=int, required=True)
    parser.add_argument("--chunk-steps", type=int, default=40)
    parser.add_argument("--max-minutes", type=float, default=300.0)
    parser.add_argument("--eval-rows", type=int, default=0)
    parser.add_argument("--gpu", default="L4", choices=["L4", "T4"])
    parser.add_argument("--resume-repo", required=True)
    parser.add_argument("--push-repo", required=True)
    parser.add_argument("--session-prefix", default="embed-campaign")
    parser.add_argument("--poll-seconds", type=float, default=60.0)
    # Everything the run was started with, so a relaunch is the same run.
    parser.add_argument("--ref", help="the commit the run trains, as on its first launch")
    parser.add_argument("--dataset-repo", help="the dataset the run trains on")
    parser.add_argument("--profile")
    parser.add_argument("--max-state-gib", type=float)
    parser.add_argument("--mine-limit", type=int)
    parser.add_argument(
        "--print-spec", action="store_true", help="print the colab-run spec and exit"
    )
    parser.add_argument(
        "--legacy-loop",
        action="store_true",
        help="use this script's own loop instead of colab-run; being retired",
    )
    args = parser.parse_args(argv)
    # Pin what a relaunch must repeat. Left unset, every session would train
    # whatever the checkout is at by then and the driver's default dataset,
    # while resuming a checkpoint that was trained on another one.
    args.ref = args.ref or head_ref()
    args.dataset_repo = args.dataset_repo or driver_default("DEFAULT_DATASET_REPO")
    return args


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    print(
        f"[campaign] pinned commit {args.ref[:12]} and dataset {args.dataset_repo}",
        flush=True,
    )
    if args.print_spec:
        print(spec_text(args), end="")
        return 0
    if args.legacy_loop:
        return legacy_main(args)
    if not hub_token().is_file():
        # Without it the VM cannot read the checkpoint it is meant to resume
        # or push the one it makes. Better to say so here than after a runtime
        # has been allocated and a session has started.
        print(
            f"no Hub token at {hub_token()}: the run resumes from and pushes its "
            "checkpoint to the Hub, so it cannot start without one.",
            file=sys.stderr,
        )
        return 2
    # One loop for every Colab run: the runner owns allocate, upload, start,
    # wait, progress, relaunch and stop. This script only says what to run.
    runner = shutil.which(RUNNER)
    if runner is None:
        print(
            f"{RUNNER} is not on PATH. This campaign delegates to it; it is the "
            "colab-run command of RESMP-DEV/colab-capacity. Pass --print-spec to "
            "see the declaration, or --legacy-loop for this script's old loop.",
            file=sys.stderr,
        )
        return 3
    with tempfile.TemporaryDirectory() as tmp:
        # A fixed name: the session prefix is the operator's, and a value with
        # a slash or a dot-dot in it must not choose where the file lands.
        path = pathlib.Path(tmp) / "campaign.toml"
        path.write_text(spec_text(args))
        print(f"[campaign] delegating to {RUNNER} ({path.name})", flush=True)
        # subprocess.call takes no `check`; it returns the command's exit code.
        return subprocess.call([runner, "run", str(path), "--poll", str(args.poll_seconds)])


def legacy_main(args: argparse.Namespace) -> int:
    last = -1
    iteration = 0
    refusals = 0
    while iteration < 10_000:
        session = f"{args.session_prefix}-{iteration:03d}"
        command = launch_command(args, session)
        print("+", " ".join(command)[:240], flush=True)
        launched = subprocess.run(command, capture_output=True, text=True, check=False)
        output = launched.stdout + launched.stderr
        print(launched.stdout[-1500:] + launched.stderr[-1500:], flush=True)
        job = JOB_ID.search(output)
        if launched.returncode or job is None:
            run(["colab", "stop", "-s", session])
            # Judged by the output, not the exit code: nothing started either
            # way, and a refusal printed with a zero exit is still a refusal.
            if is_allocation_refusal(output):
                # The runtime was refused, not the launch: another session may
                # hold the slots, or capacity is shut for the moment. The
                # iteration is not consumed, and nothing was trained.
                delay = next_delay(refusals)
                refusals += 1
                print(
                    f"[campaign] session {session} was refused a runtime; retrying in {delay:.0f}s",
                    flush=True,
                )
                journal(
                    args.session_prefix,
                    session,
                    None,
                    launched.returncode,
                    None,
                    command,
                    event="refused",
                )
                time.sleep(delay)
                continue
            print(f"[campaign] session {session} did not start a job", flush=True)
            return 1
        refusals = 0
        code = wait_for(job.group(1), args.poll_seconds)
        log = text(JOBS / job.group(1) / "output.log")
        from_hub = hub_step(args.resume_repo)
        step = max(reached_step(log), from_hub)
        print(
            f"[campaign] session {session} job {job.group(1)} exit {code} "
            f"at step {step}/{args.until_step} (Hub {from_hub})",
            flush=True,
        )
        run(["colab", "stop", "-s", session])
        journal(args.session_prefix, session, job.group(1), code, step, command)
        if "RUN-DONE" in log and step >= args.until_step:
            print(f"[campaign] run complete at step {step}", flush=True)
            return 0
        # A runtime that Colab reclaims exits non-zero after training whole
        # chunks. The step is the evidence, so a session that advanced
        # continues the run and only one that stood still ends it.
        if step <= last:
            print(
                f"[campaign] stopping: the session exited {code} at step {step} after {last}",
                flush=True,
            )
            return 1
        if code not in (0, None):
            print(
                f"[campaign] session {session} exited {code} but advanced to step "
                f"{step}; continuing",
                flush=True,
            )
        last = step
        iteration += 1
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

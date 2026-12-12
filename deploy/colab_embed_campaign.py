"""Run one resumable Colab training run across as many sessions as it takes.

Needs: `colab` on PATH and a Hub token, because every session resumes from and
pushes its checkpoint to the resume repo. Replaces: relaunching
`colab_embed_hard.py launch` by hand after every runtime, and reading each log
to learn whether the step moved.

Each iteration starts one session, waits for its job, records the step it
reached, and stops the session. The loop ends when the run prints RUN-DONE at
the target step. It stops with exit 1 on a session that does not advance the
step, so a broken loop cannot spend compute units unnoticed. A session that
exits non-zero after advancing, which is what a reclaimed runtime does,
continues the run.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import sys
import tempfile
import time

DRIVER = pathlib.Path(__file__).resolve().parent / "colab_embed_hard.py"
JOBS = pathlib.Path.home() / ".cache" / "colab-cli-jobs"
STEP = re.compile(r"\[train\] at step (\d+)/(\d+)")
RESUMED = re.compile(r"\[train\] resuming from step (\d+)")
OUT_OF_TIME = re.compile(r"\[train\] out of time at step (\d+)")
JOB_ID = re.compile(r"Detached job (\d+-\d+-[0-9a-f]+)")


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


def hub_step(resume_repo: str) -> int:
    """The step the Hub's ``progress.json`` names, or 0 when it cannot be read.

    The driver prints its step only when a session ends cleanly, so a session
    that crashed after three good checkpoints read as step 0. The Hub record
    is written by every successful push.
    """
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run(
            [
                "hf", "download", resume_repo, "progress.json",
                "--repo-type", "model", "--local-dir", tmp,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        path = pathlib.Path(tmp) / "progress.json"
        if done.returncode or not path.is_file():
            return 0
        try:
            return int(json.loads(path.read_text()).get("step", 0))
        except (TypeError, ValueError):
            return 0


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


def main(argv: list[str] | None = None) -> int:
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
    args = parser.parse_args(argv)

    last = -1
    for iteration in range(10_000):
        session = f"{args.session_prefix}-{iteration:03d}"
        launched = subprocess.run(
            [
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
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        print(launched.stdout[-1500:] + launched.stderr[-1500:], flush=True)
        job = JOB_ID.search(launched.stdout + launched.stderr)
        if launched.returncode or job is None:
            run(["colab", "stop", "-s", session])
            print(f"[campaign] session {session} did not start a job", flush=True)
            return 1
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
        if "RUN-DONE" in log and step >= args.until_step:
            print(f"[campaign] run complete at step {step}", flush=True)
            return 0
        # A runtime that Colab reclaims exits non-zero after training whole
        # chunks. The step is the evidence, so a session that advanced
        # continues the run and only one that stood still ends it.
        if step <= last:
            print(
                f"[campaign] stopping: the session exited {code} at step {step} "
                f"after {last}",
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
    return 1


if __name__ == "__main__":
    raise SystemExit(main())

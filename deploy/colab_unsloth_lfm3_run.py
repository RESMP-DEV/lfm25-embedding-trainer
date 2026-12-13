#!/usr/bin/env python3
"""Run the Unsloth embedding recipe on a Colab L4, after another job frees it.

Needs: ``colab`` on PATH, a Hub token at ~/.cache/huggingface/token and a W&B
key file. Replaces: hand-run ``colab new``, ``colab upload`` and ``colab exec``
sequences, which is how the earlier campaigns lost their runs to a session
that was still busy.

The script waits for the job named on the command line, stops that session,
opens a new L4 session, stages the repository and the credentials, and starts
the recipe detached. It prints the new job id and the exit code.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
JOB_ID = re.compile(r"Detached job (\d+-\d+-[0-9a-f]+)")


def run(argv: list[str], check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(argv)[:200], flush=True)
    return subprocess.run(argv, check=check, capture_output=True, text=True)


def job_exit(job: str, every_s: float = 60) -> int | None:
    """Wait for a job to stop and read its exit code from the job list."""
    while True:
        waiter = subprocess.Popen(
            ["colab", "job", "wait", job], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        while waiter.poll() is None:
            time.sleep(every_s)
        listing = run(["colab", "job", "list"], check=False).stdout
        for line in listing.splitlines():
            parts = line.split()
            if parts and parts[0] == job:
                if "running" in parts:
                    break
                return int(parts[parts.index("exit") + 1]) if "exit" in parts else None
        else:
            return None


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--wait-job", default="", help="job to wait for before taking the runtime")
    parser.add_argument("--wait-session", default="", help="session the waiting job holds")
    parser.add_argument("--session", default="unsloth-lora16-neg3")
    parser.add_argument("--gpu", default="L4")
    parser.add_argument("--repo", default=str(HERE.parent))
    parser.add_argument("--script", default=str(HERE / "colab_unsloth_lfm3_embed.py"))
    parser.add_argument("--wandb-key", default="")
    parser.add_argument("--script-arg", action="append", default=[])
    parser.add_argument("--timeout", type=float, default=0)
    parser.add_argument(
        "--use-session",
        default="",
        help="stage and run on a session that already exists, such as one "
        "held by colab-capacity --claim",
    )
    args = parser.parse_args()

    if args.wait_job:
        code = job_exit(args.wait_job)
        print(f"[run] job {args.wait_job} exit {code}", flush=True)
    if args.wait_session:
        run(["colab", "stop", "-s", args.wait_session], check=False)
        print(f"[run] stopped session {args.wait_session}", flush=True)

    key = args.wandb_key or str(
        pathlib.Path.home() / ".cache/alphaheng/ai-proof-algo-audit/colab/sweep/wandb_key"
    )
    token = pathlib.Path.home() / ".cache/huggingface/token"
    with tempfile.TemporaryDirectory() as tmp:
        archive = pathlib.Path(tmp) / "repo.tar.gz"
        subprocess.run(
            ["git", "-C", args.repo, "archive", "--format=tar.gz", "-o", str(archive), "HEAD"],
            check=True,
        )
        for command in (
            *(
                []
                if args.use_session
                else [["colab", "new", "--gpu", args.gpu, "-s", args.session]]
            ),
            ["colab", "upload", str(archive), "embed-hard/repo.tar.gz", "-s", args.session],
            ["colab", "upload", str(token), "embed-hard/hf_token", "-s", args.session],
            ["colab", "upload", key, "embed-hard/wandb_key", "-s", args.session],
        ):
            done = run(command, check=False)
            if done.returncode:
                print(done.stdout[-400:] + done.stderr[-400:], flush=True)
                run(["colab", "stop", "-s", args.session], check=False)
                return 1
        launched = run(
            [
                "colab",
                "exec",
                "-s",
                args.session,
                "-f",
                args.script,
                "--detach",
                "--timeout",
                str(args.timeout),
                "--",
                *args.script_arg,
            ],
            check=False,
        )
        print(launched.stdout[-600:] + launched.stderr[-300:], flush=True)
        found = JOB_ID.search(launched.stdout + launched.stderr)
        if launched.returncode or found is None:
            run(["colab", "stop", "-s", args.session], check=False)
            print("[run] the recipe did not start", flush=True)
            return 1
        print(f"[run] job {found.group(1)} on session {args.session}", flush=True)
        code = job_exit(found.group(1))
        print(f"[run] job {found.group(1)} exit {code}", flush=True)
        run(["colab", "stop", "-s", args.session], check=False)
    return 0 if code == 0 else 1


if __name__ == "__main__":
    sys.exit(main())

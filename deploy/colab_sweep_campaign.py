"""Run a list of sweep arms, one Colab session each, until every arm has a result.

Needs: ``colab`` and ``hf`` on PATH, a Hub token at ~/.cache/huggingface/token
and a W&B key file. Replaces: launching each arm by hand and tracking in a
table which arms finished. An arm whose result is already on the Hub is
skipped, so the loop can be rerun after any interruption.
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import subprocess
import tempfile
import time

HERE = pathlib.Path(__file__).resolve().parent
ARM = HERE / "colab_sweep_arm.py"
JOBS = pathlib.Path.home() / ".cache" / "colab-cli-jobs"
JOB_ID = re.compile(r"Detached job (\d+-\d+-[0-9a-f]+)")


def hub_has_result(repo: str, group: str, arm: str) -> bool:
    """Whether the Hub already holds this arm's result."""
    with tempfile.TemporaryDirectory() as tmp:
        done = subprocess.run(
            [
                "hf",
                "download",
                repo,
                f"results/{group}/{arm}/result.json",
                "--repo-type",
                "model",
                "--local-dir",
                tmp,
            ],
            capture_output=True,
            text=True,
            check=False,
        )
        return (
            done.returncode == 0
            and (pathlib.Path(tmp) / "results" / group / arm / "result.json").is_file()
        )


def job_exit(job: str, every_s: float) -> int | None:
    while True:
        waiter = subprocess.Popen(
            ["colab", "job", "wait", job], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
        )
        while waiter.poll() is None:
            time.sleep(every_s)
        listing = subprocess.run(["colab", "job", "list"], capture_output=True, text=True).stdout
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
    parser.add_argument("--arms", required=True, help="JSON list of arm objects")
    parser.add_argument("--repo", default=str(HERE.parent))
    parser.add_argument("--steps", type=int, default=150)
    parser.add_argument("--validate-every", type=int, default=50)
    parser.add_argument("--validation-rows", type=int, default=2000)
    parser.add_argument("--results-repo", default="RESMP-DEV/lfm3-embed-sweep")
    parser.add_argument("--wandb-group", default="lfm3-embed-sweep-v1")
    parser.add_argument(
        "--wandb-key",
        default=str(
            pathlib.Path.home() / ".cache/alphaheng/ai-proof-algo-audit/colab/sweep/wandb_key"
        ),
    )
    parser.add_argument("--session-prefix", default="sweep")
    args = parser.parse_args()
    arms = json.loads(pathlib.Path(args.arms).read_text())
    colab = "colab"
    with tempfile.TemporaryDirectory() as tmp:
        archive = pathlib.Path(tmp) / "repo.tar.gz"
        subprocess.run(
            ["git", "-C", args.repo, "archive", "--format=tar.gz", "-o", str(archive), "HEAD"],
            check=True,
        )
        token = pathlib.Path.home() / ".cache/huggingface/token"
        for arm in arms:
            name = arm["name"]
            if hub_has_result(args.results_repo, args.wandb_group, name):
                print(f"[sweep] {name}: result already on the Hub, skipped", flush=True)
                continue
            session = f"{args.session_prefix}-{name}"[:60]
            for command in (
                [colab, "new", "--gpu", arm.get("gpu", "L4"), "-s", session],
                [colab, "upload", str(archive), "embed-hard/repo.tar.gz", "-s", session],
                [colab, "upload", str(token), "embed-hard/hf_token", "-s", session],
                [colab, "upload", args.wandb_key, "embed-hard/wandb_key", "-s", session],
            ):
                if subprocess.call(command):
                    subprocess.call([colab, "stop", "-s", session])
                    print(f"[sweep] {name}: could not stage the session", flush=True)
                    return 1
            launched = subprocess.run(
                [
                    colab,
                    "exec",
                    "-s",
                    session,
                    "-f",
                    str(ARM),
                    "--detach",
                    "--timeout",
                    "0",
                    "--",
                    "--arm",
                    name,
                    "--batch",
                    str(arm["batch"]),
                    "--accum",
                    str(arm["accum"]),
                    "--precision",
                    arm.get("precision", "bf16"),
                    "--train-modules",
                    arm.get("train_modules", "all"),
                    "--lora-r",
                    str(arm.get("lora_r", 0)),
                    "--max-negatives",
                    str(arm.get("max_negatives", 0)),
                    "--lr",
                    str(arm.get("lr", 2e-5)),
                    "--steps",
                    str(args.steps),
                    "--validate-every",
                    str(args.validate_every),
                    "--validation-rows",
                    str(args.validation_rows),
                    "--results-repo",
                    args.results_repo,
                    "--wandb-group",
                    args.wandb_group,
                    *(["--torchao"] if arm.get("torchao") else []),
                ],
                capture_output=True,
                text=True,
            )
            print(launched.stdout[-600:] + launched.stderr[-300:], flush=True)
            found = JOB_ID.search(launched.stdout + launched.stderr)
            if launched.returncode or found is None:
                subprocess.call([colab, "stop", "-s", session])
                print(f"[sweep] {name}: the arm did not start", flush=True)
                return 1
            code = job_exit(found.group(1), 60)
            subprocess.call([colab, "stop", "-s", session])
            landed = hub_has_result(args.results_repo, args.wandb_group, name)
            print(
                f"[sweep] {name}: job {found.group(1)} exit {code}, result on the Hub: {landed}",
                flush=True,
            )
            if not landed:
                print(f"[sweep] {name}: no result was pushed; stopping", flush=True)
                return 1
    print("[sweep] every arm has a result", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

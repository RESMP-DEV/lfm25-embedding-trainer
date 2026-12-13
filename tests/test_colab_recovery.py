"""Recovery behaviour of the Colab campaign loop and the driver's checkpoint push.

A run is recoverable when a lost runtime costs one chunk and no attention: the
loop must relaunch with the run's own arguments, must not stop because a runtime
was refused at that moment, and a failed checkpoint push must not end a run
that is still training.
"""

import importlib.util
import json
import pathlib
import re
import sys
import types
import unittest.mock

import pytest

DEPLOY = pathlib.Path(__file__).resolve().parents[1] / "deploy"
DRIVER = DEPLOY / "colab_embed_hard.py"
CAMPAIGN = DEPLOY / "colab_embed_campaign.py"


def load(name: str, path: pathlib.Path):
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def campaign():
    return load("colab_embed_campaign", CAMPAIGN)


def driver():
    return load("colab_embed_hard", DRIVER)


def namespace(module, **over):
    base = dict(
        until_step=4000,
        rows=128000,
        chunk_steps=40,
        max_minutes=300.0,
        eval_rows=0,
        gpu="L4",
        resume_repo="org/resume",
        push_repo="org/push",
        session_prefix="embed-campaign",
        poll_seconds=60.0,
        ref=None,
        dataset_repo=None,
        profile=None,
        max_state_gib=None,
        mine_limit=None,
    )
    base.update(over)
    return types.SimpleNamespace(**base)


# --- the relaunch loop -------------------------------------------------------


def test_launch_command_carries_the_run_arguments():
    # The loop used to forward neither the commit nor the dataset, so a
    # relaunch trained the worktree head on the default dataset while
    # resuming a checkpoint trained on another one.
    module = campaign()
    args = namespace(
        module,
        ref="c4c28b9",
        dataset_repo="RESMP-DEV/lfm3-embed-mix-v3",
        max_state_gib=4.0,
        mine_limit=0,
        profile="auto",
    )
    command = module.launch_command(args, "embed-campaign-003")
    for flag, value in (
        ("--ref", "c4c28b9"),
        ("--dataset-repo", "RESMP-DEV/lfm3-embed-mix-v3"),
        ("--max-state-gib", "4.0"),
        ("--mine-limit", "0"),
        ("--profile", "auto"),
        ("--train-steps", "4000"),
        ("--rows", "128000"),
        ("--session", "embed-campaign-003"),
    ):
        position = command.index(flag)
        assert command[position + 1] == value


def test_launch_command_leaves_unset_options_to_the_driver():
    module = campaign()
    command = module.launch_command(namespace(module), "s")
    for flag in ("--ref", "--dataset-repo", "--profile", "--max-state-gib", "--mine-limit"):
        assert flag not in command


@pytest.mark.parametrize(
    "output",
    [
        "[colab] outcome=capacity_wait accelerator=L4 http=503\n",
        "[colab] outcome=allocation_refused http=412 accelerator=L4\n",
        "[colab] Backend returned HTTP 503 while allocating L4: ...\n",
        "[colab] Allocation refused (precondition failed). ...\n",
        "[colab] Backend returned HTTP 412 while allocating L4.\n",
    ],
)
def test_a_refused_runtime_is_recognized(output):
    assert campaign().is_allocation_refusal(output)


@pytest.mark.parametrize(
    "output",
    [
        "usage: colab new [-h] ...\nerror: unrecognized arguments\n",
        "Traceback: FileNotFoundError: repo.tar.gz\n",
        "[colab] Not signed in. Run colab auth login.\n",
    ],
)
def test_another_launch_failure_is_not_read_as_a_refusal(output):
    assert not campaign().is_allocation_refusal(output)


def test_backoff_doubles_to_a_ceiling():
    module = campaign()
    delays = [module.next_delay(n, jitter=lambda: 0.0) for n in range(6)]
    assert delays[0] == module.FLOOR
    assert delays[1] == 2 * delays[0]
    assert delays[-1] == module.CEILING == max(delays)


def test_backoff_survives_thousands_of_straight_refusals():
    # FLOOR * 2**n overflows a float near n = 1024, which is about eleven days
    # of waiting at the ceiling: exactly the unattended case this loop is for.
    module = campaign()
    for refusals in (0, 4, 1000, 1024, 5000, 10**9):
        assert module.next_delay(refusals, jitter=lambda: 0.0) == (
            module.FLOOR if refusals == 0 else module.CEILING
        )


PINNED = "c4c28b900261b79d91d19c91f5f23041c3cd26d2"
CAMPAIGN_ARGS = [
    "--until-step",
    "4000",
    "--rows",
    "128000",
    "--resume-repo",
    "o/r",
    "--push-repo",
    "o/p",
]


class FakeSubprocess:
    def __init__(self, launches):
        self.launches = launches
        self.commands = []

    def run(self, command, **_):
        self.commands.append(command)
        if command[0] == "git":
            # The loop pins the checkout's HEAD once, at start.
            return types.SimpleNamespace(returncode=0, stdout=PINNED + "\n", stderr="")
        if "launch" in command:
            code, output = self.launches.pop(0)
            return types.SimpleNamespace(returncode=code, stdout=output, stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    def call(self, argv):
        return self.run(argv).returncode


def run_campaign(monkeypatch, tmp_path, launches, sessions):
    module = campaign()
    fake = FakeSubprocess(launches)
    sleeps = []
    monkeypatch.setattr(module, "subprocess", fake)
    monkeypatch.setattr(module.time, "sleep", lambda s: sleeps.append(s))
    monkeypatch.setattr(module, "JOURNAL_DIR", tmp_path)
    monkeypatch.setattr(module, "JOB_ID", re.compile(r"Detached job (\S+)"))
    monkeypatch.setattr(module, "wait_for", lambda job, every: sessions[job]["exit"])
    monkeypatch.setattr(module, "text", lambda path: sessions[path.parent.name]["log"])
    monkeypatch.setattr(module, "hub_step", lambda repo: 0)
    # These tests are for this script's own loop, which stays behind a flag
    # while runs move onto colab-run.
    code = module.main([*CAMPAIGN_ARGS, "--legacy-loop"])
    return module, fake, sleeps, code


def test_a_refused_runtime_is_retried_and_the_run_goes_on(monkeypatch, tmp_path):
    # On 2026-12-13 the L4 slot was held by another session, so `colab new`
    # returned 412. The loop read that as a dead launch and exited.
    sessions = {
        "j1": {
            "exit": 1,
            "log": "[train] resuming from step 760 of 4000\n[train] at step 800/4000\n",
        },
        "j2": {"exit": 0, "log": "[train] at step 4000/4000\nRUN-DONE\n"},
    }
    module, fake, sleeps, code = run_campaign(
        monkeypatch,
        tmp_path,
        [
            (1, "[colab] outcome=allocation_refused http=412 accelerator=L4\n"),
            (0, "Detached job j1\n"),
            (0, "Detached job j2\n"),
        ],
        sessions,
    )
    assert code == 0
    assert len(sleeps) == 1 and sleeps[0] >= module.FLOOR
    launches = [c for c in fake.commands if "launch" in c]
    # The refused attempt and its retry share a session name: a runtime that
    # was never allocated does not consume an iteration.
    assert [c[c.index("--session") + 1] for c in launches][:2] == [
        "embed-campaign-000",
        "embed-campaign-000",
    ]


def test_the_wait_grows_with_each_refusal_and_resets_after_a_start(monkeypatch, tmp_path):
    sessions = {
        "j1": {"exit": 1, "log": "[train] at step 800/4000\n"},
        "j2": {"exit": 1, "log": "[train] at step 1600/4000\n"},
        "j3": {"exit": 0, "log": "[train] at step 4000/4000\nRUN-DONE\n"},
    }
    module, _, sleeps, code = run_campaign(
        monkeypatch,
        tmp_path,
        [
            (1, "[colab] outcome=allocation_refused http=412 accelerator=L4\n"),
            (1, "[colab] outcome=allocation_refused http=412 accelerator=L4\n"),
            (0, "Detached job j1\n"),
            (0, "[colab] outcome=capacity_wait accelerator=L4 http=503\n"),
            (0, "Detached job j2\n"),
            (0, "Detached job j3\n"),
        ],
        sessions,
    )
    assert code == 0
    floors = [s for s in sleeps]
    assert floors[0] >= module.FLOOR and floors[1] >= 2 * floors[0] / 1.25
    # The refusal after a session that started waits one floor again, not a
    # continuation of the earlier count.
    assert module.FLOOR <= floors[2] <= module.FLOOR * 1.25


def test_a_refusal_printed_with_a_zero_exit_is_still_retried(monkeypatch, tmp_path):
    # Nothing started either way; the text is the evidence, not the exit code.
    sessions = {"j1": {"exit": 0, "log": "[train] at step 4000/4000\nRUN-DONE\n"}}
    _, fake, sleeps, code = run_campaign(
        monkeypatch,
        tmp_path,
        [
            (0, "[colab] outcome=allocation_refused http=412 accelerator=L4\n"),
            (0, "Detached job j1\n"),
        ],
        sessions,
    )
    assert code == 0 and len(sleeps) == 1
    assert len([c for c in fake.commands if "launch" in c]) == 2


def test_refusals_are_journalled(monkeypatch, tmp_path):
    run_campaign(
        monkeypatch,
        tmp_path,
        [
            (1, "[colab] outcome=allocation_refused http=412 accelerator=L4\n"),
            (0, "Detached job j1\n"),
        ],
        {"j1": {"exit": 0, "log": "[train] at step 4000/4000\nRUN-DONE\n"}},
    )
    rows = [
        json.loads(line) for line in (tmp_path / "embed-campaign.jsonl").read_text().splitlines()
    ]
    assert [r["event"] for r in rows] == ["refused", "finished"]
    assert rows[0]["session"] == "embed-campaign-000" and rows[0]["job"] is None


def test_a_server_error_from_a_later_step_is_not_a_capacity_refusal(monkeypatch, tmp_path):
    # The launch's output holds every step it ran. A 5xx from an upload or
    # from the start is not a statement about capacity, and reading it as one
    # would retry a dead launch every quarter hour forever.
    later = (
        "+ colab new --gpu L4 -s embed-campaign-000\n"
        "[colab] Creating session 'embed-campaign-000'...\n"
        "[colab] Session READY.\n"
        "+ colab upload /tmp/a.tar.gz embed-hard/repo.tar.gz -s embed-campaign-000\n"
        "[colab] Upload failed: Backend returned HTTP 503 while uploading\n"
    )
    _, fake, sleeps, code = run_campaign(monkeypatch, tmp_path, [(1, later)], {})
    assert (code, sleeps) == (1, [])
    assert len([c for c in fake.commands if "launch" in c]) == 1


def test_only_the_allocation_step_is_judged():
    module = campaign()
    launch = (
        "+ colab new --gpu L4 -s s\n"
        "[colab] outcome=allocation_refused http=412 accelerator=L4\n"
        "+ colab upload x y\n"
    )
    assert module.is_allocation_refusal(launch)
    later = (
        "+ colab new --gpu L4 -s s\n[colab] Session READY.\n"
        "+ colab upload x y\n[colab] Upload failed: Backend returned HTTP 503\n"
    )
    assert not module.is_allocation_refusal(later)
    assert module.is_allocation_refusal("[colab] outcome=capacity_wait accelerator=L4")


def test_head_ref_pins_this_checkout_with_the_real_git():
    # Found in review: the root was resolved one directory too high, so with
    # --ref omitted the loop pinned a foreign commit or could not start. The
    # fake in the other tests answers any git call, which hid it.
    import subprocess as real_subprocess

    module = campaign()
    pinned = module.head_ref()
    assert len(pinned) == 40 and int(pinned, 16) >= 0
    expected = real_subprocess.run(
        ["git", "-C", str(CAMPAIGN.parent), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        check=True,
    ).stdout.strip()
    assert pinned == expected


def test_a_launch_that_fails_for_another_reason_stops_the_loop(monkeypatch, tmp_path):
    _, fake, sleeps, code = run_campaign(
        monkeypatch, tmp_path, [(2, "usage: colab new ...\nerror: bad arguments\n")], {}
    )
    assert code == 1
    assert sleeps == []
    assert len([c for c in fake.commands if "launch" in c]) == 1


def test_each_session_is_journalled_with_its_launch_arguments(monkeypatch, tmp_path):
    sessions = {"j1": {"exit": 0, "log": "[train] at step 4000/4000\nRUN-DONE\n"}}
    run_campaign(monkeypatch, tmp_path, [(0, "Detached job j1\n")], sessions)
    rows = [
        json.loads(line) for line in (tmp_path / "embed-campaign.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 1
    assert rows[0]["session"] == "embed-campaign-000" and rows[0]["job"] == "j1"
    assert rows[0]["step"] == 4000 and "o/r" in rows[0]["command"]


def test_hub_step_retries_a_failed_read():
    module = campaign()
    calls = []

    def runner(command, **_):
        calls.append(command)
        ok = len(calls) >= 3
        if ok:
            target = pathlib.Path(command[command.index("--local-dir") + 1])
            target.mkdir(parents=True, exist_ok=True)
            (target / "progress.json").write_text('{"step": 760}')
        return types.SimpleNamespace(returncode=0 if ok else 1)

    slept = []
    assert module.hub_step("o/r", runner=runner, sleep=slept.append) == 760
    assert len(calls) == 3 and len(slept) == 2


def test_hub_step_survives_a_missing_binary_and_a_document_that_is_not_an_object():
    module = campaign()

    def no_binary(command, **_):
        raise FileNotFoundError("No such file or directory: 'hf'")

    assert module.hub_step("o/r", runner=no_binary, sleep=lambda s: None) == 0

    def not_an_object(command, **_):
        target = pathlib.Path(command[command.index("--local-dir") + 1])
        target.mkdir(parents=True, exist_ok=True)
        (target / "progress.json").write_text("[1, 2, 3]")
        return types.SimpleNamespace(returncode=0)

    assert module.hub_step("o/r", runner=not_an_object, sleep=lambda s: None) == 0


def test_the_loop_pins_the_commit_and_dataset_once_and_forwards_them(monkeypatch, tmp_path):
    # Left unset, every session would train whatever the checkout is at by
    # then, and the driver's default dataset, while resuming a checkpoint
    # trained on another one.
    sessions = {"j1": {"exit": 0, "log": "[train] at step 4000/4000\nRUN-DONE\n"}}
    _, fake, _, code = run_campaign(monkeypatch, tmp_path, [(0, "Detached job j1\n")], sessions)
    assert code == 0
    launches = [c for c in fake.commands if "launch" in c]
    assert len(launches) == 1
    assert launches[0][launches[0].index("--ref") + 1] == PINNED
    assert launches[0][launches[0].index("--dataset-repo") + 1].count("/") == 1


def test_hub_step_that_stays_unreadable_reads_as_zero():
    module = campaign()

    def runner(command, **_):
        return types.SimpleNamespace(returncode=1)

    assert module.hub_step("o/r", runner=runner, sleep=lambda s: None) == 0


# --- the driver's checkpoint push --------------------------------------------


class LimitReached(Exception):
    pass


class FakeApi:
    def __init__(self, failures, file_failures=0, repo_failures=0):
        self.failures = failures
        self.file_failures = file_failures
        self.repo_failures = repo_failures
        self.folder_uploads = 0
        self.file_uploads = 0
        self.repo_creates = 0

    def create_repo(self, *_args, **_kwargs):
        self.repo_creates += 1
        if self.repo_creates <= self.repo_failures:
            raise LimitReached("401 Client Error: Unauthorized for url: huggingface.co")
        return None

    def upload_folder(self, **_kwargs):
        self.folder_uploads += 1
        if self.folder_uploads <= self.failures:
            raise LimitReached(
                "Private storage limit reached for org RESMP-DEV, please upgrade your plan"
            )
        return None

    def upload_file(self, **_kwargs):
        self.file_uploads += 1
        if self.file_uploads <= self.file_failures:
            raise LimitReached("connection reset while sending progress.json")
        return None


def fake_hub(monkeypatch, api):
    module = types.ModuleType("huggingface_hub")
    module.HfApi = lambda: api
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


def push_with(monkeypatch, tmp_path, failures, **api_kwargs):
    module = driver()
    api = FakeApi(failures, **api_kwargs)
    fake_hub(monkeypatch, api)
    prunes = []
    monkeypatch.setattr(module, "OUT", tmp_path)
    monkeypatch.setattr(module, "prune_superseded", lambda repo: prunes.append(repo) or 0.0)
    (tmp_path / module.CHECKPOINT_NAME).mkdir()
    return module, api, prunes


def test_a_failed_push_frees_space_and_retries(monkeypatch, tmp_path, capsys):
    # A three-hour run on 2026-12-12 died at its checkpoint push with the
    # org's private storage limit, and took everything since its last push.
    module, api, prunes = push_with(monkeypatch, tmp_path, failures=1)
    module.push_checkpoint("o/r", 360, 4.0)
    assert api.folder_uploads == 2 and api.file_uploads == 1
    assert prunes == ["o/r", "o/r"]
    assert "failed" in capsys.readouterr().out


def test_a_push_that_fails_twice_does_not_end_the_run(monkeypatch, tmp_path, capsys):
    module, api, _ = push_with(monkeypatch, tmp_path, failures=2)
    # The property that matters: this returns instead of raising.
    assert module.push_checkpoint("o/r", 360, 4.0) is False
    out = capsys.readouterr().out
    assert "training continues" in out and "VM only" in out
    assert api.folder_uploads == 2 and api.file_uploads == 0


def test_a_failed_progress_upload_is_retried(monkeypatch, tmp_path):
    # Weights went up, the small step record did not: the next runtime would
    # read an older step beside newer weights.
    module, api, _ = push_with(monkeypatch, tmp_path, failures=0, file_failures=1)
    assert module.push_checkpoint("o/r", 360, 4.0) is True
    assert api.folder_uploads == 2 and api.file_uploads == 2


def test_a_progress_upload_that_fails_twice_is_reported_not_raised(monkeypatch, tmp_path):
    module, api, _ = push_with(monkeypatch, tmp_path, failures=0, file_failures=2)
    assert module.push_checkpoint("o/r", 360, 4.0) is False


def test_a_repo_that_cannot_be_created_cannot_end_the_run(monkeypatch, tmp_path):
    # It sat outside the protected region, so a revoked token or a missing
    # repo ended the run from the push.
    module, api, _ = push_with(monkeypatch, tmp_path, failures=0, repo_failures=2)
    assert module.push_checkpoint("o/r", 360, 4.0) is False
    assert api.repo_creates == 2 and api.folder_uploads == 0


def test_a_clean_push_reports_success(monkeypatch, tmp_path):
    module, _, _ = push_with(monkeypatch, tmp_path, failures=0)
    assert module.push_checkpoint("o/r", 360, 4.0) is True


def test_push_streak():
    module = driver()
    assert module.push_streak(0, True) == (0, False)
    assert module.push_streak(3, True) == (0, False)
    assert module.push_streak(0, False) == (1, False)
    # Two in a row end the run: nothing further can be made durable.
    assert module.push_streak(1, False) == (2, True)
    assert module.PUSH_STREAK_LIMIT == 2


def test_a_clean_push_prunes_once(monkeypatch, tmp_path):
    module, api, prunes = push_with(monkeypatch, tmp_path, failures=0)
    module.push_checkpoint("o/r", 360, 4.0)
    assert api.folder_uploads == 1 and prunes == ["o/r"]


class Missing(Exception):
    """Stands in for huggingface_hub.errors.EntryNotFoundError."""


class MissingRepo(Exception):
    """Stands in for huggingface_hub.errors.RepositoryNotFoundError."""


class Flaky(Exception):
    """A transient transport error."""


def baseline_hub(monkeypatch, download):
    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.EntryNotFoundError = Missing
    errors.RepositoryNotFoundError = MissingRepo
    module.errors = errors
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    return Missing


def test_baseline_is_fetched_from_the_root_then_from_baseline(monkeypatch, tmp_path):
    # Baselines are uploaded to the repo root but were only ever fetched from
    # baseline/, so a fresh runtime read a stale copy or found nothing.
    (tmp_path / "fresh.json").write_text("new")
    fetched = []

    def download(repo, path_in_repo, repo_type="model"):
        fetched.append(path_in_repo)
        if path_in_repo == "baseline-dev.json":
            return str(tmp_path / "fresh.json")
        raise AssertionError("the root copy exists, so baseline/ must not be tried")

    baseline_hub(monkeypatch, download)
    target = tmp_path / "out" / "baseline-dev.json"
    target.parent.mkdir()
    driver().fetch_baseline(("o/r",), "baseline-dev.json", target)
    assert target.read_text() == "new" and fetched == ["baseline-dev.json"]

    fetched.clear()

    def download_old(repo, path_in_repo, repo_type="model"):
        fetched.append(path_in_repo)
        if path_in_repo == "baseline/baseline-dev.json":
            return str(tmp_path / "fresh.json")
        raise Missing("not found")

    baseline_hub(monkeypatch, download_old)
    driver().fetch_baseline(("o/r",), "baseline-dev.json", target)
    assert fetched == ["baseline-dev.json", "baseline/baseline-dev.json"]


def test_a_baseline_missing_everywhere_is_left_out_not_raised(monkeypatch, tmp_path):
    # This runs after training and evaluation. A baseline must not take the
    # publication of a finished run down with it.
    baseline_hub(monkeypatch, None)

    def download(*_args, **_kwargs):
        raise MissingRepo("404")

    sys.modules["huggingface_hub"].hf_hub_download = download
    target = tmp_path / "x.json"
    assert driver().fetch_baseline(("o/r",), "baseline-dev.json", target) is False
    assert not target.exists()


def test_a_transient_error_on_the_root_is_retried_there_first(monkeypatch, tmp_path):
    # The other location holds what an older run wrote, so a network blip on
    # the root must not quietly publish a stale copy.
    (tmp_path / "fresh.json").write_text("new")
    (tmp_path / "old.json").write_text("old")
    tried = []

    def download(repo, path_in_repo, repo_type="model"):
        tried.append(path_in_repo)
        if path_in_repo == "baseline-dev.json":
            if len([t for t in tried if t == path_in_repo]) == 1:
                raise Flaky("connection reset")
            return str(tmp_path / "fresh.json")
        return str(tmp_path / "old.json")

    baseline_hub(monkeypatch, download)
    target = tmp_path / "out" / "baseline-dev.json"
    target.parent.mkdir()
    assert driver().fetch_baseline(("o/r",), "baseline-dev.json", target) is True
    assert target.read_text() == "new"
    assert tried == ["baseline-dev.json", "baseline-dev.json"]


def test_a_transient_error_on_the_root_falls_through_to_the_old_location(monkeypatch, tmp_path):
    (tmp_path / "fresh.json").write_text("old copy")
    tried = []

    def download(repo, path_in_repo, repo_type="model"):
        tried.append(path_in_repo)
        if path_in_repo.startswith("baseline/"):
            return str(tmp_path / "fresh.json")
        raise Flaky("connection reset")

    baseline_hub(monkeypatch, download)
    target = tmp_path / "out" / "baseline-dev.json"
    target.parent.mkdir()
    # The root is tried, retried once, and only then is the old location read.
    assert driver().fetch_baseline(("o/r",), "baseline-dev.json", target) is True
    assert tried == ["baseline-dev.json", "baseline-dev.json", "baseline/baseline-dev.json"]


def test_publication_uploads_only_what_this_run_produced():
    # A stage that was left out leaves no file; a finished run must not fail
    # at publication for that.
    text = DRIVER.read_text(encoding="utf-8")
    body = text[
        text.index("artifacts: list[pathlib.Path] = [receipt]") : text.index(
            'print("[push] model and receipt ->"'
        )
    ]
    assert "if target.is_file() or fetch_baseline(repos, name, target)" in body
    assert "tuple(dict.fromkeys((args.push_repo, args.resume_repo)))" in body
    assert "if (OUT / name).is_file()" in body


# --- the campaign as a declaration -------------------------------------------


class SpecTest(unittest.TestCase):
    def test_the_spec_takes_its_entry_arguments_from_the_driver(self) -> None:
        # One definition: the same function the launch half calls.
        import tomllib
        import types

        module = campaign()
        args = module.parse_args(
            [*CAMPAIGN_ARGS, "--gpu", "T4", "--profile", "auto", "--max-state-gib", "4.0"]
        )
        document = tomllib.loads(module.spec_text(args))
        driver = module.load_driver()
        values = types.SimpleNamespace(
            ref=args.ref,
            profile="auto",
            rows=128000,
            train_steps=4000,
            chunk_steps=40,
            stages="train,eval",
            eval_rows=0,
            mine_limit=0,
            max_minutes=300.0,
            max_state_gib=4.0,
            dataset_repo=args.dataset_repo,
            resume_repo="o/r",
            push_repo="o/p",
        )
        self.assertEqual(document["entry"]["args"], driver.remote_command(values))
        self.assertEqual((document["name"], document["accelerator"]), ("embed-campaign", "T4"))
        self.assertEqual(
            document["progress"],
            {"repo": "o/r", "file": "progress.json", "key": "step", "target": 4000},
        )
        self.assertEqual(document["source"]["upload_as"], "embed-hard/repo.tar.gz")
        self.assertEqual(document["source"]["ref"], args.ref)
        self.assertTrue(document["entry"]["script"].endswith("colab_embed_hard.py"))

    def test_an_argument_left_unset_takes_the_driver_default(self) -> None:
        import tomllib

        module = campaign()
        document = tomllib.loads(module.spec_text(module.parse_args(CAMPAIGN_ARGS)))
        args = document["entry"]["args"]
        self.assertEqual(args[args.index("--profile") + 1], "auto")
        self.assertEqual(args[args.index("--max-state-gib") + 1], "4.0")


class DelegateTest(unittest.TestCase):
    def setUp(self) -> None:
        self.calls = []
        self.specs = []

    def wrap(self):
        import subprocess

        real = subprocess
        calls, specs = self.calls, self.specs

        class Wrap:
            def run(self, *args, **kwargs):
                return real.run(*args, **kwargs)

            # The real signature: subprocess.call takes no `check`, and a
            # fake that accepted one hid a TypeError until a live launch.
            def call(self, argv):
                calls.append(argv)
                specs.append(pathlib.Path(argv[2]).read_text())
                return 7

        return Wrap()

    def test_by_default_the_campaign_hands_the_run_to_colab_run(self) -> None:
        module = campaign()
        which = lambda name: "/tools/colab-run" if name == "colab-run" else None  # noqa: E731
        with (
            unittest.mock.patch.object(module, "subprocess", self.wrap()),
            unittest.mock.patch.object(module.shutil, "which", which),
        ):
            code = module.main([*CAMPAIGN_ARGS, "--poll-seconds", "5"])
        self.assertEqual(code, 7)
        self.assertEqual(self.calls[0][:2], ["/tools/colab-run", "run"])
        self.assertEqual(self.calls[0][-2:], ["--poll", "5.0"])
        self.assertTrue(self.specs[0].startswith("schema = 1"))

    def test_without_the_runner_it_says_what_is_missing(self) -> None:
        import contextlib
        import io

        module = campaign()
        err = io.StringIO()
        with (
            unittest.mock.patch.object(module.shutil, "which", lambda name: None),
            contextlib.redirect_stderr(err),
        ):
            code = module.main(CAMPAIGN_ARGS)
        self.assertEqual(code, 3)
        self.assertIn("colab-run is not on PATH", err.getvalue())

    def test_print_spec_prints_the_declaration_and_runs_nothing(self) -> None:
        import contextlib
        import io

        module = campaign()
        out = io.StringIO()
        with (
            unittest.mock.patch.object(module, "subprocess", self.wrap()),
            contextlib.redirect_stdout(out),
        ):
            code = module.main([*CAMPAIGN_ARGS, "--print-spec"])
        self.assertEqual(code, 0)
        self.assertEqual(self.calls, [])
        self.assertIn("[progress]", out.getvalue())

    def test_the_legacy_loop_is_still_reachable_on_request(self) -> None:
        source = CAMPAIGN.read_text(encoding="utf-8")
        self.assertIn('"--legacy-loop"', source)
        self.assertIn("return legacy_main(args)", source)


class SecondReviewTest(unittest.TestCase):
    """Findings from the re-review of the recovery PR."""

    def install(self, download):
        module = types.ModuleType("huggingface_hub")
        module.hf_hub_download = download
        errors = types.ModuleType("huggingface_hub.errors")
        errors.EntryNotFoundError = Missing
        errors.RepositoryNotFoundError = MissingRepo
        module.errors = errors
        sys.modules["huggingface_hub"] = module
        sys.modules["huggingface_hub.errors"] = errors

    def test_a_copy_failure_is_a_failed_fetch_not_a_crash(self) -> None:
        # A full VM disk after a good download must not take publication down.
        import shutil as real_shutil
        import tempfile as real_tempfile

        out = pathlib.Path(real_tempfile.mkdtemp())
        self.addCleanup(real_shutil.rmtree, out)
        self.install(lambda *a, **k: out / "downloaded")
        real_copy = real_shutil.copyfile

        def failing_copy(src, dst):
            raise OSError(28, "No space left on device")

        try:
            with unittest.mock.patch.object(real_shutil, "copyfile", failing_copy):
                result = driver().fetch_baseline(("o/r",), "baseline-dev.json", out / "x.json")
        finally:
            real_shutil.copyfile = real_copy
        self.assertFalse(result)
        self.assertFalse((out / "x.json").exists())

    def test_the_push_repo_is_looked_in_before_the_resume_repo(self) -> None:
        # Publication targets the push repo; the two are the same only while
        # both keep their defaults.
        tried = []

        def download(repo, path_in_repo, repo_type="model"):
            tried.append((repo, path_in_repo))
            raise Missing("not found")

        self.install(download)
        driver().fetch_baseline(("push", "resume"), "b.json", pathlib.Path("/nonexistent/x"))
        self.assertEqual(
            tried,
            [
                ("push", "b.json"),
                ("resume", "b.json"),
                ("push", "baseline/b.json"),
                ("resume", "baseline/b.json"),
            ],
        )

    def test_control_characters_in_a_value_cannot_add_keys_to_the_spec(self) -> None:
        import tomllib

        module = campaign()
        self.assertEqual(module.toml_string('a"b'), '"a\\"b"')
        self.assertEqual(module.toml_string("a\nb"), '"a\\nb"')
        parsed = tomllib.loads("x = " + module.toml_string('evil\n[entry]\nscript = "x"'))
        self.assertEqual(parsed, {"x": 'evil\n[entry]\nscript = "x"'})

    def test_the_spec_file_name_does_not_depend_on_the_session_prefix(self) -> None:
        source = CAMPAIGN.read_text(encoding="utf-8")
        self.assertIn('pathlib.Path(tmp) / "campaign.toml"', source)
        self.assertNotIn('f"{args.session_prefix}.toml"', source)

    def test_a_missing_hub_token_stops_before_anything_runs(self) -> None:
        import contextlib
        import io

        module = campaign()
        err = io.StringIO()
        calls = []

        class Never:
            def __call__(self, argv):
                calls.append(argv)
                raise AssertionError("ran a command")

        with (
            unittest.mock.patch.object(
                module, "hub_token", lambda: pathlib.Path("/nonexistent/token")
            ),
            contextlib.redirect_stderr(err),
        ):
            code = module.main(CAMPAIGN_ARGS)
        self.assertEqual(code, 2)
        self.assertIn("no Hub token", err.getvalue())
        self.assertEqual(calls, [])

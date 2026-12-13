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
    )
    command = module.launch_command(args, "embed-campaign-003")
    for flag, value in (
        ("--ref", "c4c28b9"),
        ("--dataset-repo", "RESMP-DEV/lfm3-embed-mix-v3"),
        ("--max-state-gib", "4.0"),
        ("--mine-limit", "0"),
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


class FakeSubprocess:
    def __init__(self, launches):
        self.launches = launches
        self.commands = []

    def run(self, command, **_):
        self.commands.append(command)
        if "launch" in command:
            code, output = self.launches.pop(0)
            return types.SimpleNamespace(returncode=code, stdout=output, stderr="")
        return types.SimpleNamespace(returncode=0, stdout="", stderr="")

    call = run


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
    code = module.main(
        ["--until-step", "4000", "--rows", "128000", "--resume-repo", "o/r", "--push-repo", "o/p"]
    )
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
        json.loads(line)
        for line in (tmp_path / "embed-campaign.jsonl").read_text().splitlines()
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


def test_hub_step_that_stays_unreadable_reads_as_zero():
    module = campaign()

    def runner(command, **_):
        return types.SimpleNamespace(returncode=1)

    assert module.hub_step("o/r", runner=runner, sleep=lambda s: None) == 0


# --- the driver's checkpoint push --------------------------------------------


class LimitReached(Exception):
    pass


class FakeApi:
    def __init__(self, failures):
        self.failures = failures
        self.folder_uploads = 0
        self.file_uploads = 0

    def create_repo(self, *_args, **_kwargs):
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
        return None


def fake_hub(monkeypatch, api):
    module = types.ModuleType("huggingface_hub")
    module.HfApi = lambda: api
    monkeypatch.setitem(sys.modules, "huggingface_hub", module)


def push_with(monkeypatch, tmp_path, failures):
    module = driver()
    api = FakeApi(failures)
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


def test_a_clean_push_prunes_once(monkeypatch, tmp_path):
    module, api, prunes = push_with(monkeypatch, tmp_path, failures=0)
    module.push_checkpoint("o/r", 360, 4.0)
    assert api.folder_uploads == 1 and prunes == ["o/r"]


class Missing(Exception):
    """Stands in for huggingface_hub.errors.EntryNotFoundError."""


def baseline_hub(monkeypatch, download):
    module = types.ModuleType("huggingface_hub")
    module.hf_hub_download = download
    errors = types.ModuleType("huggingface_hub.errors")
    errors.EntryNotFoundError = Missing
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
    driver().fetch_baseline("o/r", "baseline-dev.json", target)
    assert target.read_text() == "new" and fetched == ["baseline-dev.json"]

    fetched.clear()

    def download_old(repo, path_in_repo, repo_type="model"):
        fetched.append(path_in_repo)
        if path_in_repo == "baseline/baseline-dev.json":
            return str(tmp_path / "fresh.json")
        raise Missing("not found")

    baseline_hub(monkeypatch, download_old)
    driver().fetch_baseline("o/r", "baseline-dev.json", target)
    assert fetched == ["baseline-dev.json", "baseline/baseline-dev.json"]


def test_baseline_missing_everywhere_is_an_error(monkeypatch, tmp_path):
    baseline_hub(monkeypatch, None)

    def download(*_args, **_kwargs):
        raise Missing("no")

    sys.modules["huggingface_hub"].hf_hub_download = download
    with pytest.raises(FileNotFoundError, match="neither at the root nor under baseline"):
        driver().fetch_baseline("o/r", "baseline-dev.json", tmp_path / "x.json")

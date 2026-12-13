"""Regression tests for the Colab driver's stage gating.

The driver only runs on a Colab VM, so these pin the control flow that a
runtime would otherwise have to discover the hard way.
"""

import pathlib

DEPLOY = pathlib.Path(__file__).resolve().parents[1] / "deploy"
DRIVER = DEPLOY / "colab_embed_hard.py"
CAMPAIGN = DEPLOY / "colab_embed_campaign.py"


def source() -> str:
    return DRIVER.read_text(encoding="utf-8")


def test_the_training_loop_is_not_gated_on_eval_rows():
    # --eval-rows 0 means "score the full splits". An earlier version read it as
    # "do not train": it fetched the negatives, found no checkpoint, and printed
    # RUN-DONE at step 0.
    assert 'if "train" in stages and args.eval_rows:' not in source()


def test_a_run_that_trained_nothing_refuses_to_report_success():
    assert "no step was trained, so this run did nothing" in source()


def campaign() -> object:
    import importlib.util

    spec = importlib.util.spec_from_file_location("colab_embed_campaign", CAMPAIGN)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_campaign_reports_the_highest_step_a_log_proves():
    module = campaign()
    log = (
        "[train] resuming from step 120 of 4000\n"
        "[train] at step 160/4000\n"
        "[train] out of time at step 160; relaunch to continue\n"
    )
    assert module.reached_step(log) == 160


def test_a_log_with_no_step_evidence_reads_as_zero():
    module = campaign()
    assert module.reached_step("[prepare] staged\nRUN-DONE\n") == 0


def test_every_checkpoint_push_prunes_the_superseded_objects():
    # Four checkpoint commits stored four full copies and filled the org's
    # private storage on 2026-12-12.
    text = source()
    body = text[text.index("def push_checkpoint") : text.index("def prune_supported")]
    assert "prune_superseded(resume_repo)" in body


def test_the_prune_can_only_drop_files_under_checkpoint():
    text = source()
    body = text[text.index("def prune_superseded") : text.index("def parse_stages")]
    assert 'item.filename.startswith("checkpoint/")' in body
    assert "rewrite_history=True" in body


def test_the_run_refuses_to_train_when_the_prune_is_unsupported():
    text = source()
    assert "cannot delete superseded " in text
    assert "prune_supported()" in text


def test_the_campaign_takes_the_larger_of_log_and_hub_step():
    module = campaign()
    import inspect

    # The loop lives in legacy_main now; a run delegates to colab-run by default.
    source = inspect.getsource(module.legacy_main)
    assert "hub_step(args.resume_repo)" in source
    assert "max(reached_step(log), from_hub)" in source

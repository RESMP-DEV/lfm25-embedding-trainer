"""Regression tests for the Colab driver's stage gating.

The driver only runs on a Colab VM, so these pin the control flow that a
runtime would otherwise have to discover the hard way.
"""

import pathlib

DRIVER = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "colab_embed_hard.py"


def source() -> str:
    return DRIVER.read_text(encoding="utf-8")


def test_the_training_loop_is_not_gated_on_eval_rows():
    # --eval-rows 0 means "score the full splits". An earlier version read it as
    # "do not train": it fetched the negatives, found no checkpoint, and printed
    # RUN-DONE at step 0.
    assert 'if "train" in stages and args.eval_rows:' not in source()


def test_a_run_that_trained_nothing_refuses_to_report_success():
    assert "no step was trained, so this run did nothing" in source()

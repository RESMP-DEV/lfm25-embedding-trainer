"""Pure tests for the hard-negative run plan: no torch, no modal, no network."""

from __future__ import annotations

import json
from pathlib import Path

from lfm25_embedding_trainer.run_plan import (
    MINED_FULL_NAME,
    build_plan,
    epoch_steps,
    is_due,
    mined_cache_complete,
    slice_jsonl,
)

FULL_EPOCH_STEPS = 9869  # ceil(315788 / 16 / 2)


def test_epoch_steps_full_mix_v2_split() -> None:
    assert epoch_steps(315788, 16, 2) == FULL_EPOCH_STEPS


def test_epoch_steps_ceilings() -> None:
    assert epoch_steps(0, 16, 2) == 0
    assert epoch_steps(1, 16, 2) == 1
    assert epoch_steps(16, 16, 2) == 1
    assert epoch_steps(17, 16, 2) == 1
    assert epoch_steps(33, 16, 2) == 2


def test_epoch_steps_rejects_nonpositive_sizes() -> None:
    for batch, accum in ((0, 2), (16, 0)):
        try:
            epoch_steps(10, batch, accum)
        except ValueError:
            continue
        raise AssertionError(f"expected ValueError for batch={batch}, accum={accum}")


def test_is_due_boundaries() -> None:
    assert is_due(0, 500, 9869)
    assert is_due(500, 500, 9869)
    assert is_due(9500, 500, 9869)
    assert not is_due(499, 500, 9869)
    assert not is_due(9869, 500, 9869)  # step == total never fires
    assert not is_due(500, 0, 9869)  # cadence disabled
    assert not is_due(500, -1, 9869)


def test_mined_cache_complete(tmp_path: Path) -> None:
    missing = tmp_path / "missing.jsonl"
    assert not mined_cache_complete(missing, 3)

    short = tmp_path / "short.jsonl"
    short.write_text('{"a": 1}\n{"a": 2}\n')
    assert not mined_cache_complete(short, 3)

    exact = tmp_path / "exact.jsonl"
    exact.write_text('{"a": 1}\n{"a": 2}\n{"a": 3}\n')
    assert mined_cache_complete(exact, 3)

    long_file = tmp_path / "long.jsonl"
    long_file.write_text('{"a": 1}\n' * 4)
    assert not mined_cache_complete(long_file, 3)


def test_slice_jsonl_writes_first_rows(tmp_path: Path) -> None:
    source = tmp_path / "train.jsonl"
    rows = [{"i": i} for i in range(10)]
    source.write_text("".join(json.dumps(r) + "\n" for r in rows))
    target = tmp_path / "sliced.jsonl"
    sliced = slice_jsonl(source, target, 3)
    assert sliced == target
    assert len(target.read_text().splitlines()) == 3
    assert json.loads(target.read_text().splitlines()[0]) == {"i": 0}

    zero = tmp_path / "zero.jsonl"
    slice_jsonl(source, zero, 0)
    assert zero.read_text() == ""

    overshot = tmp_path / "overshot.jsonl"
    slice_jsonl(source, overshot, 100)
    assert len(overshot.read_text().splitlines()) == 10


def test_build_plan_overrides_and_argv_lists() -> None:
    plan = build_plan(
        315788,
        16,
        2,
        checkpoint_every_steps=250,
        validate_every_steps=333,
        max_steps_override=17,
    )
    assert plan.expected_steps == 17
    overrides = plan.config_overrides
    assert overrides["checkpoint_every_steps"] == 250
    assert overrides["validate_every_steps"] == 333
    assert overrides["max_steps"] == 17
    assert overrides["batch_size"] == 16
    assert overrides["gradient_accumulation_steps"] == 2
    assert overrides["gradient_checkpointing"] is True
    assert isinstance(overrides["model_id"], str)

    for name in ("baseline_dev", "baseline_test", "mine", "train", "eval_dev", "eval_test"):
        argv = getattr(plan, name)
        assert isinstance(argv, tuple), name
        assert all(isinstance(part, str) for part in argv), name
        for part in argv:
            assert "&&" not in part
            assert "|" not in part
            assert ";" not in part
            assert "$" not in part

    # A full run mines every row into the full cache file, without a --limit flag.
    assert plan.mined_path.endswith(MINED_FULL_NAME)
    assert "--limit" not in plan.mine


def test_build_plan_smoke_plan_uses_limit_and_override_steps() -> None:
    plan = build_plan(315788, 16, 2, mine_limit=40, max_steps_override=3)
    assert plan.expected_steps == 3
    assert plan.mined_path.endswith("train.mined.smoke.jsonl")
    assert plan.mine[plan.mine.index("--limit") + 1] == "40"


def test_build_plan_trains_the_packaged_base_not_the_output_dir(tmp_path: Path) -> None:
    plan = build_plan(
        315788,
        8,
        4,
        packaged_model="/root/lfm3-1.7b-base-st",
        out_dir=tmp_path,
        validation_pairs="/root/data/dev-validation.jsonl",
    )
    # A runtime model_id that named the output directory would train nothing.
    assert plan.config_overrides["model_id"] == "/root/lfm3-1.7b-base-st"
    assert str(tmp_path / "model") not in plan.config_overrides.values()


def test_build_plan_validates_on_the_given_file_and_counts_a_full_epoch() -> None:
    plan = build_plan(
        315788,
        8,
        4,
        validation_pairs="/root/data/dev-validation.jsonl",
    )
    assert plan.expected_steps == 9869  # ceil(315788 / 8 / 4)
    argv = plan.train
    assert argv[argv.index("--validation-pairs") + 1] == "/root/data/dev-validation.jsonl"
    assert plan.validation_pairs == "/root/data/dev-validation.jsonl"
    json.dumps(plan.as_dict())  # the plan must stay receipt-safe

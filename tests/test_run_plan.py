"""Pure tests for the hard-negative run plan: no torch, no modal, no network."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from lfm25_embedding_trainer.run_plan import (
    MINED_FULL_NAME,
    build_plan,
    epoch_steps,
    fits_deadline,
    is_due,
    mined_cache_complete,
    next_chunk_steps,
    sample_rows,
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


def test_sample_rows_is_seeded_uniform_and_preserves_file_order(tmp_path: Path) -> None:
    source = tmp_path / "in.jsonl"
    source.write_text("".join(f'{{"n": {i}}}\n' for i in range(50)))
    first = sample_rows(source, tmp_path / "a.jsonl", 10, 42)
    second = sample_rows(source, tmp_path / "b.jsonl", 10, 42)
    other = sample_rows(source, tmp_path / "c.jsonl", 10, 7)
    picked_a = [json.loads(line)["n"] for line in first.read_text().splitlines()]
    picked_b = [json.loads(line)["n"] for line in second.read_text().splitlines()]
    picked_c = [json.loads(line)["n"] for line in other.read_text().splitlines()]
    assert picked_a == picked_b, "the same seed must give the same sample"
    assert picked_a != picked_c, "a different seed must give a different sample"
    assert picked_a == sorted(picked_a), "file order is preserved"
    assert len(set(picked_a)) == 10
    with pytest.raises(ValueError):
        sample_rows(source, tmp_path / "d.jsonl", 51, 42)


def test_a_subset_gets_its_own_mined_negatives_file(tmp_path: Path) -> None:
    full = build_plan(315788, 8, 4, out_dir=tmp_path)
    subset = build_plan(
        64000,
        8,
        4,
        out_dir=tmp_path,
        train_path="/root/data/train.subset-64000-seed42.jsonl",
    )
    assert full.mined_path.endswith(MINED_FULL_NAME)
    assert subset.mined_path.endswith("train.mined.64000r.jsonl")
    mine = subset.mine
    assert mine[mine.index("--input") + 1] == "/root/data/train.subset-64000-seed42.jsonl"
    assert subset.expected_steps == 2000  # ceil(64000 / 8 / 4)


def test_evaluation_batch_size_is_passed_only_when_it_is_not_the_default() -> None:
    default = build_plan(64000, 8, 4)
    larger = build_plan(64000, 8, 4, eval_batch_size=64)
    assert "--batch-size" not in default.eval_test
    assert larger.eval_test[larger.eval_test.index("--batch-size") + 1] == "64"
    assert larger.baseline_dev[larger.baseline_dev.index("--batch-size") + 1] == "64"


def test_next_chunk_steps_clamps_to_what_remains():
    assert next_chunk_steps(0, 10, 4) == 4
    assert next_chunk_steps(8, 10, 4) == 2
    assert next_chunk_steps(10, 10, 4) == 0
    with pytest.raises(ValueError):
        next_chunk_steps(0, 10, 0)


def test_fits_deadline_keeps_a_push_reserve():
    # A chunk that cannot be pushed afterwards is lost when the runtime goes.
    assert fits_deadline(2000.0, 1000.0, reserve_seconds=600.0)
    assert not fits_deadline(1500.0, 1000.0, reserve_seconds=600.0)
    assert fits_deadline(1600.0, 1000.0, reserve_seconds=600.0)

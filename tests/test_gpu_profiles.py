"""Pure-Python tests for the per-GPU training profiles: no torch."""

import pytest

from lfm25_embedding_trainer import gpu_profiles


def test_classify_matches_whole_tokens():
    assert gpu_profiles.classify("NVIDIA L4") == "L4"
    assert gpu_profiles.classify("Tesla T4") == "T4"
    assert gpu_profiles.classify("NVIDIA L40S") is None
    assert gpu_profiles.classify("NVIDIA RTX 4090") is None


def test_profile_for_refuses_an_unmeasured_gpu():
    # Guessing a batch size for an unknown GPU is the defect this module removes.
    with pytest.raises(ValueError, match="no GPU profile"):
        gpu_profiles.profile_for("NVIDIA H100 80GB HBM3")


def test_l4_profile_uses_its_native_bfloat16():
    profile = gpu_profiles.profile_for("NVIDIA L4")
    assert profile.native_bfloat16 is True
    assert profile.precision == "bf16"
    # The default row is measured on real mined negatives, not the synthetic ones.
    assert "a real chunk on 2026-12-12" in profile.basis
    assert profile.seconds_per_example == 2.07
    # 20.86 GiB reserved on a 22.03 GiB card: about 1.2 GiB of headroom.
    assert profile.reserved_gib == 20.86
    assert profile.memory_gib - profile.reserved_gib > 1.0
    # Same batch width and effective batch as the L40S run.
    assert (profile.batch_size, profile.batch_size * profile.gradient_accumulation_steps) == (8, 32)


def test_t4_profile_does_not_ask_for_emulated_bfloat16():
    profile = gpu_profiles.profile_for("Tesla T4")
    assert profile.native_bfloat16 is False
    assert profile.precision == "fp16"


def test_every_profile_declares_a_basis():
    for key, profile in gpu_profiles.PROFILES.items():
        assert profile.key == key
        assert profile.as_dict()["basis"] == profile.basis


def test_full_adamw_variant_is_reachable_by_key_not_by_gpu_name():
    # The GPU name selects the default; the variant is an explicit choice.
    assert gpu_profiles.profile_for("NVIDIA L4").key == "L4"
    assert gpu_profiles.PROFILES["L4-full-adamw"].optimizer == "adamw"
    assert gpu_profiles.PROFILES["L4-full-adamw"].batch_size == 2


def test_t4_profile_records_the_measured_fp16_failure():
    assert "unscale FP16 gradients" in gpu_profiles.PROFILES["T4"].basis

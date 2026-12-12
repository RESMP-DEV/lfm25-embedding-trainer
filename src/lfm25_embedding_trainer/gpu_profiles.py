"""Training settings per GPU tier, in one place.

Replaces: a batch size and optimizer chosen by whoever wrote the last deploy
script, which is how an L4 ended up with a T4-sized profile. Pure Python, no
torch: every function here is testable on a machine that cannot import it.

The numbers are measured, not estimated. ``MEASURED`` names the run behind
each row; a row without a measurement is marked ``basis="unmeasured"`` and
must not be treated as tuned.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass


@dataclass(frozen=True)
class GpuProfile:
    """Settings for one GPU tier."""

    key: str
    memory_gib: float
    native_bfloat16: bool
    precision: str
    optimizer: str
    batch_size: int
    gradient_accumulation_steps: int
    eval_batch_size: int
    # Measured on the named run: 0.0 means not measured.
    seconds_per_example: float
    reserved_gib: float
    basis: str

    def as_dict(self) -> dict[str, object]:
        return asdict(self)


# The L4 numbers come from runs on 2026-12-12: an NVIDIA L4 with 22.03 GiB,
# torch 2.14.1+cu130, LFM3-1.7B-Base, max_length 512, gradient checkpointing
# on. "Reserved" is torch's peak reserved memory, against 22.03 GiB on the
# card. Where a row says "probe" the negatives were synthetic (the positive
# repeated seven times, six steps per arm); the default row was re-measured on
# real mined negatives.
_L4_PROBE = "L4 memory probe 2026-12-12"

PROFILES: dict[str, GpuProfile] = {
    "T4": GpuProfile(
        key="T4",
        memory_gib=14.9,
        native_bfloat16=False,
        precision="fp16",
        optimizer="adamw8bit",
        batch_size=4,
        gradient_accumulation_steps=8,
        eval_batch_size=32,
        seconds_per_example=0.0,
        reserved_gib=0.0,
        basis=(
            "unmeasured by this module; fp16 because bfloat16 is emulated on a "
            "T4. The trainer's fp16 path failed at its first optimizer step on "
            "torch 2.14.1 ('Attempting to unscale FP16 gradients'), so measure "
            "and fix before relying on this row"
        ),
    ),
    "L4": GpuProfile(
        key="L4",
        memory_gib=22.03,
        native_bfloat16=True,
        precision="bf16",
        optimizer="adamw8bit",
        batch_size=8,
        gradient_accumulation_steps=4,
        eval_batch_size=32,
        seconds_per_example=2.07,
        reserved_gib=20.86,
        basis=(
            "a real chunk on 2026-12-12: 256 mined rows, six optimizer steps of "
            "32 examples in 397 s (2.07 s per example), 20.86 GiB reserved of "
            "22.03 on seven mined negatives per row. The earlier probe with "
            "synthetic negatives measured 18.28 GiB and 2.24 s per example, so "
            "real negatives cost more memory. Same batch width and effective "
            "batch as the L40S run; the 8-bit state file was 3.27 GiB and "
            "pushed after the chunk"
        ),
    ),
    "L4-full-adamw": GpuProfile(
        key="L4-full-adamw",
        memory_gib=22.03,
        native_bfloat16=True,
        precision="bf16",
        optimizer="adamw",
        batch_size=2,
        gradient_accumulation_steps=16,
        eval_batch_size=32,
        seconds_per_example=1.80,
        reserved_gib=19.96,
        basis=(
            f"{_L4_PROBE}: arm B at batch 2, accumulation 4, 14.43 s per step "
            "of 8 examples, 19.96 GiB reserved. Full AdamW moments, one in-batch "
            "negative instead of seven, and a state file of about 13.6 GB that "
            "is not pushed after each chunk. Full AdamW at batch 8 left only "
            "0.64 GiB reserved headroom (arm A, 21.39 GiB) and is not a profile. "
            "Measured with synthetic negatives; real ones cost the default "
            "profile 2.6 GiB more"
        ),
    ),
}

_TOKENS = {
    "T4": re.compile(r"(^|[^A-Z0-9])T4([^0-9]|$)"),
    "L4": re.compile(r"(^|[^A-Z0-9])L4([^0-9]|$)"),
}


def classify(gpu_name: str) -> str | None:
    """Return the profile key for a device name, or None when unknown.

    Whole tokens only, so "NVIDIA L40S" is not an L4.
    """
    upper = gpu_name.upper()
    for key, pattern in _TOKENS.items():
        if pattern.search(upper):
            return key
    return None


def profile_for(gpu_name: str) -> GpuProfile:
    """Return the default profile for a device name; refuse an unknown GPU.

    An unknown GPU has no measured settings, so guessing a batch size would
    reproduce the defect this module exists to remove.
    """
    key = classify(gpu_name)
    if key is None:
        raise ValueError(
            f"no GPU profile for {gpu_name!r}; known tiers: {', '.join(sorted(PROFILES))}"
        )
    return PROFILES[key]

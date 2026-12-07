"""Tests for the optional 8-bit AdamW optimizer selection.

Training runs on a CUDA host where torch and bitsandbytes are installed, and
local torch is blocked on the development host, so this module never imports
either package.  The optimizer classes are replaced by fakes that record their
keyword arguments, which keeps the selection logic testable without a GPU.
"""

from __future__ import annotations

import sys
import types
from pathlib import Path
from typing import Any

import pytest

from lfm25_embedding_trainer.training import (
    OPTIMIZER_ADAMW,
    OPTIMIZER_ADAMW8BIT,
    SUPPORTED_OPTIMIZERS,
    TrainConfig,
    build_optimizer,
)

TOML_CONFIG = """\
model_id = "LiquidAI/LFM3-1.7B-Base-st"
model_revision = "main"
max_length = 512
batch_size = 4
learning_rate = 2e-5
weight_decay = 0.1
warmup_ratio = 0.1
epochs = 1
temperature = 0.05
gradient_accumulation_steps = 1
seed = 42
"""


class FakeAdamW:
    """Stand-in for ``torch.optim.AdamW`` that records its keyword arguments."""

    def __init__(self, params: Any, **kwargs: Any) -> None:
        self.params = params
        self.kwargs = kwargs


class FakeAdamW8bit:
    """Stand-in for ``bitsandbytes.optim.AdamW8bit``."""

    def __init__(self, params: Any, **kwargs: Any) -> None:
        self.params = params
        self.kwargs = kwargs


class ForbiddenAdamW:
    """Fails loudly when the 8-bit path reaches for the torch optimizer."""

    def __init__(self, params: Any, **kwargs: Any) -> None:
        raise AssertionError("the adamw8bit path must not build a torch optimizer")


def install_fake_torch(monkeypatch: pytest.MonkeyPatch, adamw: type = FakeAdamW) -> None:
    """Put a fake ``torch.optim`` in front of the blocked real torch."""
    optim = types.ModuleType("torch.optim")
    optim.AdamW = adamw
    torch = types.ModuleType("torch")
    torch.optim = optim
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "torch.optim", optim)


def install_fake_bitsandbytes(monkeypatch: pytest.MonkeyPatch) -> None:
    """Put a fake ``bitsandbytes.optim`` in front of the real package."""
    optim = types.ModuleType("bitsandbytes.optim")
    optim.AdamW8bit = FakeAdamW8bit
    bitsandbytes = types.ModuleType("bitsandbytes")
    bitsandbytes.optim = optim
    monkeypatch.setitem(sys.modules, "bitsandbytes", bitsandbytes)
    monkeypatch.setitem(sys.modules, "bitsandbytes.optim", optim)


def make_config(optimizer: str = OPTIMIZER_ADAMW) -> TrainConfig:
    """Build a config with the test defaults and the named optimizer."""
    return TrainConfig(
        model_id="LiquidAI/LFM3-1.7B-Base-st",
        model_revision="main",
        max_length=512,
        batch_size=4,
        learning_rate=2e-5,
        weight_decay=0.1,
        warmup_ratio=0.1,
        epochs=1,
        temperature=0.05,
        gradient_accumulation_steps=1,
        seed=42,
        optimizer=optimizer,
    )


def write_config(path: Path, optimizer: str | None = None) -> Path:
    """Write a minimal training config, optionally naming an optimizer."""
    lines = TOML_CONFIG.splitlines()
    if optimizer is not None:
        lines.append(f'optimizer = "{optimizer}"')
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def test_supported_optimizers_are_adamw_and_adamw8bit() -> None:
    assert SUPPORTED_OPTIMIZERS == ("adamw", "adamw8bit")


def test_train_config_defaults_to_adamw() -> None:
    config = make_config()

    assert config.optimizer == OPTIMIZER_ADAMW
    assert config.optimizer == "adamw"


def test_train_config_loads_the_optimizer_key(tmp_path: Path) -> None:
    path = write_config(tmp_path / "train.toml", OPTIMIZER_ADAMW8BIT)

    config = TrainConfig.load(path)

    assert config.optimizer == OPTIMIZER_ADAMW8BIT


def test_train_config_load_without_the_optimizer_key_keeps_the_default(tmp_path: Path) -> None:
    path = write_config(tmp_path / "train.toml")

    config = TrainConfig.load(path)

    assert config.optimizer == OPTIMIZER_ADAMW


def test_train_config_rejects_an_unknown_optimizer() -> None:
    with pytest.raises(ValueError, match="unknown optimizer"):
        make_config("lbfgs")


def test_train_config_load_rejects_an_unknown_optimizer(tmp_path: Path) -> None:
    path = write_config(tmp_path / "train.toml", "lbfgs")

    with pytest.raises(ValueError, match="unknown optimizer"):
        TrainConfig.load(path)


def test_build_optimizer_uses_torch_adamw_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_torch(monkeypatch)
    install_fake_bitsandbytes(monkeypatch)
    config = make_config()

    optimizer = build_optimizer(config, ["parameters"], fused_allowed=True)

    assert isinstance(optimizer, FakeAdamW)
    assert optimizer.params == ["parameters"]
    assert optimizer.kwargs == {"lr": 2e-5, "weight_decay": 0.1, "fused": True}


def test_build_optimizer_keeps_the_fused_flag_off_when_it_is_not_allowed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)
    config = make_config()

    optimizer = build_optimizer(config, ["parameters"], fused_allowed=False)

    assert isinstance(optimizer, FakeAdamW)
    assert optimizer.kwargs["fused"] is False


def test_build_optimizer_uses_the_8bit_class_when_requested(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch)
    install_fake_bitsandbytes(monkeypatch)
    config = make_config(OPTIMIZER_ADAMW8BIT)

    optimizer = build_optimizer(config, ["parameters"], fused_allowed=True)

    assert isinstance(optimizer, FakeAdamW8bit)
    assert optimizer.params == ["parameters"]
    assert optimizer.kwargs["lr"] == 2e-5
    assert optimizer.kwargs["weight_decay"] == 0.1
    assert optimizer.kwargs["betas"] == (0.9, 0.999)
    assert optimizer.kwargs["eps"] == pytest.approx(1e-8)
    assert "fused" not in optimizer.kwargs


def test_the_8bit_optimizer_never_builds_a_torch_optimizer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    install_fake_torch(monkeypatch, adamw=ForbiddenAdamW)
    install_fake_bitsandbytes(monkeypatch)
    config = make_config(OPTIMIZER_ADAMW8BIT)

    optimizer = build_optimizer(config, ["parameters"], fused_allowed=True)

    assert isinstance(optimizer, FakeAdamW8bit)


def test_build_optimizer_rejects_an_unknown_optimizer(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fake_torch(monkeypatch)
    config = make_config()
    config.optimizer = "lbfgs"

    with pytest.raises(ValueError, match="unknown optimizer"):
        build_optimizer(config, ["parameters"], fused_allowed=True)


def test_both_loops_record_the_optimizer_in_the_receipt() -> None:
    """The receipt key lives in the loop bodies, which need torch to run."""
    package = Path(__file__).resolve().parents[1] / "src" / "lfm25_embedding_trainer"

    for name in ("training.py", "reranker.py"):
        source = (package / name).read_text(encoding="utf-8")
        assert '"optimizer": config.optimizer' in source

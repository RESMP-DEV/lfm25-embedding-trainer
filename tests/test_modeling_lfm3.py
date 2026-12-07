"""Tests for the LFM3 embedding path.

The module under test never imports PyTorch at import time, so these tests run
on a machine where local PyTorch execution is blocked.
"""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lfm25_embedding_trainer.modeling import (
    _copy_compatible_remote_code,
    _patch_shortconv_seq_idx,
    _ship_remote_code,
    is_shortconv_class,
    pooling_mode_from_model,
    remote_code_source,
    resolve_pooling_mode,
)

REPOSITORY_ROOT = Path(__file__).resolve().parents[1]


def _load_packaging_script() -> ModuleType:
    path = REPOSITORY_ROOT / "scripts" / "package_lfm3_st.py"
    spec = importlib.util.spec_from_file_location("package_lfm3_st", path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_lasttoken_pooling_is_selected_from_legacy_keys() -> None:
    config = {
        "word_embedding_dimension": 2048,
        "pooling_mode_cls_token": False,
        "pooling_mode_mean_tokens": False,
        "pooling_mode_max_tokens": False,
        "pooling_mode_mean_sqrt_len_tokens": False,
        "pooling_mode_weightedmean_tokens": False,
        "pooling_mode_lasttoken": True,
    }
    assert resolve_pooling_mode(config) == "lasttoken"


def test_cls_pooling_is_selected_from_legacy_keys() -> None:
    assert resolve_pooling_mode({"pooling_mode_cls_token": True}) == "cls"


def test_modern_pooling_key_is_selected() -> None:
    assert resolve_pooling_mode({"pooling_mode": "lasttoken"}) == "lasttoken"


def test_missing_pooling_declaration_uses_the_default() -> None:
    assert resolve_pooling_mode({}) == "cls"
    assert resolve_pooling_mode(None) == "cls"


def test_ambiguous_pooling_declaration_is_rejected() -> None:
    with pytest.raises(ValueError, match="several modes"):
        resolve_pooling_mode({"pooling_mode_cls_token": True, "pooling_mode_lasttoken": True})


def test_unsupported_pooling_mode_is_rejected() -> None:
    with pytest.raises(ValueError, match="unsupported pooling mode"):
        resolve_pooling_mode({"pooling_mode_mean_sqrt_len_tokens": True})


class _PoolingStub:
    def __init__(self, config: dict[str, Any]) -> None:
        self._config = config

    def get_config_dict(self) -> dict[str, Any]:
        return self._config


class _ModelStub:
    def __init__(self, modules: list[Any]) -> None:
        self._modules = modules

    def modules(self) -> list[Any]:
        return self._modules


def test_pooling_mode_is_read_from_the_loaded_model() -> None:
    model = _ModelStub([_PoolingStub({"pooling_mode": "lasttoken"})])
    assert pooling_mode_from_model(model) == "lasttoken"


def test_model_without_a_pooling_module_has_no_declared_mode() -> None:
    assert pooling_mode_from_model(_ModelStub([_PoolingStub({"transformer_task": "x"})])) is None
    assert pooling_mode_from_model(_ModelStub([])) is None


def test_shortconv_classes_are_matched_by_name() -> None:
    assert is_shortconv_class("Lfm2ShortConv")
    assert is_shortconv_class("Lfm3ShortConv")
    assert not is_shortconv_class("Lfm3Attention")
    assert not is_shortconv_class("Lfm2Model")


class Lfm2ShortConv:
    def slow_forward(self, value: int) -> int:
        return value + 1


class Lfm3ShortConv:
    def forward(self, value: int) -> int:
        return value


def test_lfm2_shortconv_is_patched_to_accept_seq_idx() -> None:
    module = Lfm2ShortConv()

    class Model:
        def modules(self) -> list[Any]:
            return [module]

    assert _patch_shortconv_seq_idx(Model()) is True
    assert module.slow_forward(2, seq_idx="unused") == 3
    assert _patch_shortconv_seq_idx(Model()) is False


def test_lfm3_shortconv_without_slow_forward_is_skipped() -> None:
    module = Lfm3ShortConv()

    class Model:
        def modules(self) -> list[Any]:
            return [module]

    assert _patch_shortconv_seq_idx(Model()) is False


def test_model_without_short_convolution_is_not_an_error() -> None:
    class Model:
        def modules(self) -> list[Any]:
            return []

    assert _patch_shortconv_seq_idx(Model()) is False


def test_remote_code_without_the_lfm2_helper_is_copied_unchanged(tmp_path: Path) -> None:
    source = tmp_path / "modeling_lfm3.py"
    source.write_text("class Lfm3ShortConv:\n    pass\n")
    destination = tmp_path / "destination.py"

    assert _copy_compatible_remote_code(source, destination) is True
    assert destination.read_text() == source.read_text()


def test_missing_remote_code_is_skipped(tmp_path: Path) -> None:
    destination = tmp_path / "destination.py"

    assert _copy_compatible_remote_code(None, destination) is False
    assert not destination.exists()


def test_lfm2_remote_code_still_receives_the_seq_idx_shim(tmp_path: Path) -> None:
    source = tmp_path / "modeling_lfm2_bidirectional.py"
    source.write_text(
        "def _noncausal_shortconv_forward(\n"
        "    self,\n"
        "    hidden_states,\n"
        ") -> object:\n"
        "    return hidden_states\n"
    )
    destination = tmp_path / "destination.py"

    assert _copy_compatible_remote_code(source, destination) is True
    assert "seq_idx" in destination.read_text()


def test_native_transformers_classes_have_no_remote_code() -> None:
    class Native:
        pass

    Native.__module__ = "transformers.models.lfm3.modeling_lfm3"
    assert remote_code_source(Native) is None


def test_local_classes_report_their_source_file() -> None:
    assert remote_code_source(Lfm3ShortConv) == Path(__file__)


def test_remote_code_siblings_ship_with_the_saved_checkpoint(tmp_path: Path) -> None:
    remote_directory = tmp_path / "remote"
    remote_directory.mkdir()
    (remote_directory / "__init__.py").write_text("")
    (remote_directory / "lfm3_conv.py").write_text("def helper():\n    pass\n")
    module_path = remote_directory / "modeling_lfm3.py"
    module_path.write_text("class Lfm3Model:\n    pass\n")
    spec = importlib.util.spec_from_file_location("fake_lfm3_modeling", module_path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    destination = tmp_path / "saved"

    shipped = _ship_remote_code(module.Lfm3Model, destination)

    assert {path.name for path in shipped} == {"lfm3_conv.py", "modeling_lfm3.py"}
    assert (destination / "modeling_lfm3.py").is_file()
    assert not (destination / "__init__.py").exists()


def _fake_checkpoint(root: Path) -> Path:
    source = root / "LFM3-1.7B-Base"
    source.mkdir(parents=True)
    (source / "config.json").write_text(json.dumps({"model_type": "lfm3"}))
    (source / "model.safetensors").write_bytes(b"weights" * 1024)
    (source / "tokenizer.json").write_text("{}")
    (source / "tokenizer_config.json").write_text("{}")
    (source / "modeling_lfm3.py").write_text("class Lfm3ShortConv:\n    pass\n")
    return source


def test_packaging_writes_the_layout_without_copying_weights(tmp_path: Path) -> None:
    script = _load_packaging_script()
    source = _fake_checkpoint(tmp_path)
    destination = tmp_path / "LFM3-1.7B-Base-st"

    report = script.build_package(source, destination, 2048)

    assert report["pooling_mode"] == "lasttoken"
    for name in (
        "modules.json",
        "1_Pooling/config.json",
        "2_Normalize/config.json",
        "config_sentence_transformers.json",
        "sentence_bert_config.json",
    ):
        assert (destination / name).is_file(), name
    weights = destination / "model.safetensors"
    assert weights.is_symlink()
    assert weights.resolve() == (source / "model.safetensors").resolve()
    assert weights.lstat().st_size < (source / "model.safetensors").stat().st_size
    pooling = json.loads((destination / "1_Pooling" / "config.json").read_text())
    assert pooling["pooling_mode_lasttoken"] is True
    assert pooling["word_embedding_dimension"] == 2048
    prompts = json.loads((destination / "config_sentence_transformers.json").read_text())
    assert set(prompts["prompts"]) == {"query", "document"}

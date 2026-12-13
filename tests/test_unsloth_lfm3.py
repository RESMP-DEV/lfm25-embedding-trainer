"""Tests for adapting Unsloth's LFM2 LoRA defaults to LFM3.

The module imports without torch or Unsloth, so these run off the GPU; the
Colab run proves the adaptation against the installed Unsloth and the model.
"""

from types import SimpleNamespace

import pytest

from lfm25_embedding_trainer import unsloth_lfm3

LFM2_TYPES = frozenset(("lfm2", "lfm2_moe"))
LFM2_DEFAULTS = ["q_proj", "k_proj", "v_proj", "out_proj", "in_proj", "w1", "w2", "w3"]


def llama_module(calls: list | None = None):
    """Stand in for ``unsloth.models.llama`` with the three names the adaptation reads."""
    calls = calls if calls is not None else []

    def previous(model):
        calls.append(model)
        kinds = unsloth_lfm3.model_types(getattr(model, "config", None))
        if not kinds & LFM2_TYPES:
            return ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
        return list(LFM2_DEFAULTS)

    return SimpleNamespace(
        _LFM2_MODEL_TYPES=LFM2_TYPES,
        _LFM2_DEFAULT_TARGET_MODULES=list(LFM2_DEFAULTS),
        _default_lora_target_modules=previous,
    )


def model(model_type: str):
    return SimpleNamespace(config=SimpleNamespace(model_type=model_type))


def test_lfm3_gets_every_projection_and_the_llama_list_is_not_used():
    module = llama_module()
    unsloth_lfm3.adapt_unsloth(module)
    targets = module._default_lora_target_modules(model("lfm3"))
    assert set(targets) == set(unsloth_lfm3.LFM3_LORA_TARGET_MODULES)
    assert {"o_proj", "in_proj", "out_proj", "w1", "w2", "w3"} <= set(targets)
    assert not {"up_proj", "down_proj"} & set(targets)


def test_lfm2_and_unrelated_models_keep_unsloths_own_decision():
    calls: list = []
    module = llama_module(calls)
    unsloth_lfm3.adapt_unsloth(module)
    assert module._default_lora_target_modules(model("lfm2")) == LFM2_DEFAULTS
    assert "gate_proj" in module._default_lora_target_modules(model("llama"))
    assert len(calls) == 2


def test_model_type_on_a_text_config_is_found():
    module = llama_module()
    unsloth_lfm3.adapt_unsloth(module)
    vision = SimpleNamespace(
        config=SimpleNamespace(model_type="lfm3_vl", text_config=SimpleNamespace(model_type="Lfm3"))
    )
    assert module._default_lora_target_modules(vision) == list(
        unsloth_lfm3.LFM3_LORA_TARGET_MODULES
    )
    assert unsloth_lfm3.model_types(None) == frozenset()


def test_adapting_twice_does_not_wrap_twice_and_registers_the_type():
    module = llama_module()
    first = unsloth_lfm3.adapt_unsloth(module)
    second = unsloth_lfm3.adapt_unsloth(module)
    assert first == second
    assert {"lfm2", "lfm3", "lfm3_moe"} <= module._LFM2_MODEL_TYPES


@pytest.mark.parametrize(
    "missing",
    ["_LFM2_MODEL_TYPES", "_LFM2_DEFAULT_TARGET_MODULES", "_default_lora_target_modules"],
)
def test_a_moved_lfm2_support_is_refused_not_skipped(missing):
    module = llama_module()
    delattr(module, missing)
    with pytest.raises(RuntimeError, match=missing):
        unsloth_lfm3.adapt_unsloth(module)


def test_coverage_names_targets_that_matched_no_module():
    attention = SimpleNamespace(q_proj=1, k_proj=1, v_proj=1, o_proj=1)
    convolution = SimpleNamespace(in_proj=1, out_proj=1)
    mlp = SimpleNamespace(w1=1, w3=1)
    report = unsloth_lfm3.target_coverage(
        [("", attention), ("", convolution), ("", mlp)], unsloth_lfm3.LFM3_LORA_TARGET_MODULES
    )
    assert report["missing"] == ["w2"]
    assert report["counts"] == {
        "in_proj": 1,
        "k_proj": 1,
        "o_proj": 1,
        "out_proj": 1,
        "q_proj": 1,
        "v_proj": 1,
        "w1": 1,
        "w2": 0,
        "w3": 1,
    }


def test_adapters_are_counted_by_target_name():
    class Tuner:
        def __init__(self, layer_name):
            self.layer_name = layer_name

    named = [
        ("model.layers.0.conv.w1", Tuner("model.layers.0.conv.w1")),
        ("model.layers.1.attention.q_proj", Tuner("model.layers.1.attention.q_proj")),
        ("model.layers.1.attention.q_proj.base_layer", object()),
    ]
    assert unsloth_lfm3.adapted_modules(iter(named), Tuner) == {"q_proj": 1, "w1": 1}

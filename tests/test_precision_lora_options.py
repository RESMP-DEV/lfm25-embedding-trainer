"""Tests for the precision, trainable-module, negative-cap and LoRA options.

The module imports without torch, so these are behaviour tests; the CUDA paths
they switch on are proven on the GPU by the measurement run.
"""

import json
import pathlib
from types import SimpleNamespace

import pytest

from lfm25_embedding_trainer import modeling, training


def config(**overrides):
    base = dict(
        model_id="m",
        model_revision="main",
        max_length=512,
        batch_size=1,
        learning_rate=1e-4,
        weight_decay=0.0,
        warmup_ratio=0.0,
        epochs=1,
        temperature=0.05,
        gradient_accumulation_steps=1,
        seed=1,
    )
    return training.TrainConfig(**{**base, **overrides})


def test_lora_alpha_defaults_to_twice_the_rank():
    assert config(lora_r=8).lora_alpha == 16
    assert config(lora_r=16, lora_alpha=48).lora_alpha == 48


def test_lora_settings_are_validated():
    with pytest.raises(ValueError):
        config(lora_r=0, lora_alpha=16)
    with pytest.raises(ValueError):
        config(lora_r=-1)


def test_unknown_trainable_modules_and_negative_caps_are_refused():
    with pytest.raises(ValueError):
        config(train_modules="some")
    with pytest.raises(ValueError):
        config(max_negatives=-1)


def test_bf16_mixed_loads_fp32_master_weights_and_others_keep_native_dtype():
    torch_module = SimpleNamespace(float32="f32", float16="f16")
    mixed = modeling.resolve_load_dtype(config(precision="bf16_mixed"), "cuda", torch_module)
    assert mixed == "f32"
    assert modeling.resolve_load_dtype(config(precision="bf16"), "cuda", torch_module) is None
    assert modeling.resolve_load_dtype(config(precision="fp8"), "cuda", torch_module) is None
    assert modeling.resolve_load_dtype(config(precision="fp16"), "cuda", torch_module) == "f16"


class _Parameter:
    def __init__(self):
        self.requires_grad = True

    def requires_grad_(self, value):
        self.requires_grad = value


class _Model:
    def __init__(self):
        self.named = {
            "layers.0.conv.in_proj.weight": _Parameter(),
            "layers.0.conv.conv.weight": _Parameter(),
            "layers.0.attn.q_proj.weight": _Parameter(),
            "embed_tokens.weight": _Parameter(),
        }

    def named_parameters(self):
        return self.named.items()


def test_no_conv_freezes_only_the_conv_blocks():
    model = _Model()
    assert modeling.apply_trainable_modules(model, "no_conv") == 2
    assert [name for name, p in model.named.items() if not p.requires_grad] == [
        "layers.0.conv.in_proj.weight",
        "layers.0.conv.conv.weight",
    ]
    assert modeling.apply_trainable_modules(_Model(), "all") == 0
    with pytest.raises(ValueError):
        modeling.apply_trainable_modules(_Model(), "some")


def test_the_negative_cap_keeps_the_first_n_per_row(tmp_path: pathlib.Path):
    row = {
        "source": "s",
        "source_id": "d1",
        "query_id": "q1",
        "query": "q",
        "positive": {"text": "p"},
        "negatives": [{"source": "s", "source_id": f"n{i}", "text": f"n{i}"} for i in range(7)],
    }
    path = tmp_path / "pairs.jsonl"
    path.write_text(json.dumps(row) + "\n")
    assert len(training._load_pairs(path)[0][4]) == 7
    assert len(training._load_pairs(path, 3)[0][4]) == 3


def test_an_adapter_model_cannot_be_saved_unmerged():
    encoder = object.__new__(modeling.EmbeddingEncoder)
    # PEFT names the wrapper after the task; the guard must accept those names.
    encoder.model = [SimpleNamespace(auto_model=type("PeftModelForFeatureExtraction", (), {})())]
    with pytest.raises(ValueError, match="merge_lora"):
        encoder.save(pathlib.Path("unused"))


def _arm_module():
    import importlib.util

    path = pathlib.Path(__file__).resolve().parents[1] / "deploy" / "colab_sweep_arm.py"
    spec = importlib.util.spec_from_file_location("colab_sweep_arm", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_sweep_arm_collects_its_validation_records_in_order():
    module = _arm_module()
    stdout = "\n".join(
        [
            '{"step": 50, "train/loss": 1.0}',
            '{"validation_at_step": 50, "validation/mrr": 0.41}',
            "not json at all",
            '{"validation_at_step": 100, "validation/mrr": 0.55}',
        ]
    )
    history = module.validation_history(stdout)
    assert [row["validation_at_step"] for row in history] == [50, 100]
    assert [row["validation/mrr"] for row in history] == [0.41, 0.55]

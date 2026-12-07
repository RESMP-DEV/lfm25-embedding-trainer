import ast
import inspect
from collections.abc import Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from lfm25_embedding_trainer.modeling import (
    _copy_compatible_remote_code,
    _patch_shortconv_seq_idx,
    accelerator_backend,
    device_type,
    enforce_precision_dtypes,
    load_sentence_transformer,
    resolve_load_dtype,
)


def test_rocm_reuses_cuda_device_but_is_identified() -> None:
    torch_module = SimpleNamespace(version=SimpleNamespace(hip="7.2.1", cuda=None))
    assert accelerator_backend(torch_module, "cuda") == "rocm"


def test_nvidia_cuda_is_not_mislabeled_as_rocm() -> None:
    torch_module = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="13.0"))
    assert accelerator_backend(torch_module, "cuda") == "cuda"


def test_indexed_rocm_device_is_identified() -> None:
    torch_module = SimpleNamespace(version=SimpleNamespace(hip="7.2.1", cuda=None))
    assert device_type("cuda:0") == "cuda"
    assert accelerator_backend(torch_module, "cuda:0") == "rocm"


def test_indexed_nvidia_device_is_not_mislabeled_as_rocm() -> None:
    torch_module = SimpleNamespace(version=SimpleNamespace(hip=None, cuda="13.0"))
    assert device_type("cuda:1") == "cuda"
    assert accelerator_backend(torch_module, "cuda:1") == "cuda"


def test_shortconv_patch_ignores_transformers5_seq_idx() -> None:
    pytest.importorskip(
        "transformers.models.lfm2.modeling_lfm2",
        exc_type=ImportError,
    )
    from transformers.models.lfm2.modeling_lfm2 import Lfm2ShortConv

    class LegacyShortConv(Lfm2ShortConv):
        def __init__(self):
            pass

        def slow_forward(self, value):  # ty: ignore[invalid-method-override]
            return value + 1

    module = LegacyShortConv()

    class Model:
        def modules(self):
            return [module]

    assert _patch_shortconv_seq_idx(Model()) is True
    assert module.slow_forward(2, seq_idx="unused") == 3  # ty: ignore[unknown-argument]
    assert _patch_shortconv_seq_idx(Model()) is False
    assert "seq_idx" not in inspect.signature(LegacyShortConv.slow_forward).parameters


def test_saved_remote_code_accepts_seq_idx(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text(
        "def _noncausal_shortconv_forward(\n"
        "    self,\n"
        "    attention_mask: Optional[torch.Tensor] = None,\n"
        ") -> torch.Tensor:\n"
        "    return attention_mask\n"
    )
    destination = tmp_path / "destination.py"
    _copy_compatible_remote_code(source, destination)
    tree = ast.parse(destination.read_text())
    function = next(
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_noncausal_shortconv_forward"
    )
    assert [argument.arg for argument in function.args.kwonlyargs] == ["seq_idx"]


def test_saved_remote_code_patch_tolerates_signature_formatting(tmp_path: Path) -> None:
    source = tmp_path / "source.py"
    source.write_text(
        "def _noncausal_shortconv_forward(self, hidden_states, attention_mask = None)->object:\n"
        "    return hidden_states\n"
    )
    destination = tmp_path / "destination.py"

    _copy_compatible_remote_code(source, destination)

    namespace: dict[str, object] = {}
    exec(destination.read_text(), namespace)
    forward = cast(Callable[..., Any], namespace["_noncausal_shortconv_forward"])
    signature = inspect.signature(forward)
    assert signature.parameters["seq_idx"].kind is inspect.Parameter.KEYWORD_ONLY


class _PinnedRemoteShortConv:
    """Stub of the LiquidAI remote code whose forward delegates to slow_forward."""

    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    def forward(self, *args: Any, **kwargs: Any) -> Any:
        return self.slow_forward(*args, **kwargs)

    def slow_forward(
        self,
        hidden_states: Any,
        past_key_values: Any = None,
        cache_position: Any = None,
        attention_mask: Any = None,
    ) -> Any:
        self.calls.append({"past_key_values": past_key_values})
        return hidden_states


def test_patched_shortconv_accepts_transformers5_cache_keyword() -> None:
    module = _PinnedRemoteShortConv()

    class Model:
        def modules(self) -> list[Any]:
            return [module]

    assert _patch_shortconv_seq_idx(Model()) is True
    cache = object()
    # transformers 5.26 dispatches with hidden_states=... and cache=... keywords.
    assert module.forward(hidden_states=7, cache=cache, attention_mask=None) == 7
    assert module.calls == [{"past_key_values": cache}]
    # An explicit past_key_values wins over the renamed keyword.
    module.forward(hidden_states=7, past_key_values="sentinel", cache=cache)
    # A missing cache stays absent so non-cached forwards keep their old shape,
    # and seq_idx is dropped because the pinned signature does not consume it.
    module.forward(hidden_states=7, seq_idx="packed")
    assert module.calls[-2:] == [{"past_key_values": "sentinel"}, {"past_key_values": None}]
    assert _patch_shortconv_seq_idx(Model()) is False


class _CacheAwareRemoteShortConv(_PinnedRemoteShortConv):
    def slow_forward(  # noqa: F811 - deliberate variant of the pinned signature
        self,
        hidden_states: Any,
        cache: Any = None,
        attention_mask: Any = None,
    ) -> Any:
        self.calls.append({"cache": cache})
        return hidden_states


def test_patched_shortconv_forwards_cache_when_pinned_code_accepts_cache() -> None:
    module = _CacheAwareRemoteShortConv()

    class Model:
        def modules(self) -> list[Any]:
            return [module]

    assert _patch_shortconv_seq_idx(Model()) is True
    cache = object()
    assert module.forward(hidden_states=7, cache=cache) == 7
    assert module.calls == [{"cache": cache}]


class _SavedSeqIdxShimShortConv(_PinnedRemoteShortConv):
    """Stub of a saved checkpoint's shimmed _noncausal_shortconv_forward."""

    def slow_forward(  # noqa: F811 - deliberate variant of the pinned signature
        self,
        hidden_states: Any,
        past_key_values: Any = None,
        *,
        seq_idx: Any = None,
    ) -> Any:
        self.calls.append({"past_key_values": past_key_values, "seq_idx": seq_idx})
        return hidden_states


def test_patched_shortconv_covers_saved_checkpoints_seq_idx_shim() -> None:
    module = _SavedSeqIdxShimShortConv()

    class Model:
        def modules(self) -> list[Any]:
            return [module]

    # Saved checkpoints reload with the shipped seq_idx shim but no cache
    # parameter, so the wrapper must still apply for the cache rename.
    assert _patch_shortconv_seq_idx(Model()) is True
    cache = object()
    assert module.forward(hidden_states=7, cache=cache) == 7
    assert module.calls == [{"past_key_values": cache, "seq_idx": None}]
    # seq_idx keeps flowing when the saved signature consumes it.
    module.forward(hidden_states=7, seq_idx="packed")
    assert module.calls[-1] == {"past_key_values": None, "seq_idx": "packed"}
    assert _patch_shortconv_seq_idx(Model()) is False


class _RecordingLoader:
    """Stub of the SentenceTransformer loader that records its keyword arguments."""

    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def __call__(self, model_id: str, **kwargs: Any) -> str:
        self.calls.append((model_id, kwargs))
        return model_id


def test_load_dtype_is_forwarded_to_the_loader() -> None:
    loader = _RecordingLoader()
    load_sentence_transformer(
        "some/embedding-model",
        revision="main",
        device="cuda",
        loader=loader,
        load_dtype="torch.float16",
    )
    model_id, kwargs = loader.calls[0]
    assert model_id == "some/embedding-model"
    assert kwargs["model_kwargs"]["dtype"] == "torch.float16"
    assert kwargs["revision"] == "main"
    assert kwargs["device"] == "cuda"
    assert kwargs["trust_remote_code"] is True


def test_default_load_dtype_leaves_the_dtype_kwarg_absent() -> None:
    loader = _RecordingLoader()
    load_sentence_transformer(
        "some/embedding-model",
        revision="main",
        device="cpu",
        loader=loader,
    )
    _, kwargs = loader.calls[0]
    assert "dtype" not in kwargs["model_kwargs"]


def test_fp16_on_cuda_resolves_the_fp16_load_dtype() -> None:
    torch_module = SimpleNamespace(float16="torch.float16")
    config = SimpleNamespace(precision="fp16")
    assert resolve_load_dtype(config, "cuda", torch_module) == "torch.float16"


def test_bf16_keeps_the_native_checkpoint_dtype() -> None:
    torch_module = SimpleNamespace(float16="torch.float16")
    config = SimpleNamespace(precision="bf16")
    assert resolve_load_dtype(config, "cuda", torch_module) is None


def test_fp32_keeps_the_native_checkpoint_dtype() -> None:
    torch_module = SimpleNamespace(float16="torch.float16")
    config = SimpleNamespace(precision="fp32")
    assert resolve_load_dtype(config, "cuda", torch_module) is None


def test_fp16_guard_rejects_bf16_parameters() -> None:
    config = SimpleNamespace(precision="fp16")
    parameters = [SimpleNamespace(dtype="torch.bfloat16")]
    with pytest.raises(ValueError) as error:
        enforce_precision_dtypes(config, parameters)
    message = str(error.value)
    assert "torch.bfloat16" in message
    assert "load_dtype" in message


def test_fp16_guard_accepts_fp16_parameters() -> None:
    config = SimpleNamespace(precision="fp16")
    enforce_precision_dtypes(config, [SimpleNamespace(dtype="torch.float16")])


def test_fp16_guard_compares_an_explicit_expected_dtype() -> None:
    config = SimpleNamespace(precision="fp16")
    parameters = [SimpleNamespace(dtype="torch.float16")]
    enforce_precision_dtypes(config, parameters, expected_dtype="torch.float16")
    with pytest.raises(ValueError, match="torch.bfloat16"):
        enforce_precision_dtypes(
            config,
            [SimpleNamespace(dtype="torch.bfloat16")],
            expected_dtype="torch.float16",
        )


def test_fp16_guard_is_inert_for_other_precisions() -> None:
    config = SimpleNamespace(precision="bf16")
    enforce_precision_dtypes(config, [SimpleNamespace(dtype="torch.float32")])

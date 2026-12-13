"""Adapt Unsloth's LFM2 support to LFM3.

Unsloth knows LFM2 in one place that decides what LoRA trains: a default
target-module list picked by ``model_type`` (``_default_lora_target_modules``
in ``unsloth.models.llama``). LFM3 keeps LFM2's block layout, the short
convolution and the gated attention, so the list carries over. Two projection
names differ: the attention output projection is ``o_proj`` in LFM3 where
LFM2 called it ``out_proj``, and LFM3 adds a small ``gate_proj`` to attention.
The convolution keeps ``in_proj`` and ``out_proj``; the MLP keeps ``w1``,
``w2`` and ``w3``.

Without this adaptation Unsloth falls back to its Llama list, which trains
attention and misses the convolution blocks and the MLP. That is the same
mistake Liquid AI's fine-tuning note warns about for LFM2.

Nothing here imports torch or Unsloth: the adaptation takes the
``unsloth.models.llama`` module as an argument, so it is testable off the GPU.
It is a local patch kept in this repository; it is not sent upstream.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

LFM3_MODEL_TYPE = "lfm3"
LFM3_MOE_MODEL_TYPE = "lfm3_moe"
LFM3_ADAPTED_TYPES = frozenset((LFM3_MODEL_TYPE, LFM3_MOE_MODEL_TYPE))

# Every LFM3 projection a LoRA adapter should sit on. ``gate_proj`` (the
# attention gate, hidden size by head count) is left out on purpose: LFM2's
# list does not adapt it either.
LFM3_LORA_TARGET_MODULES: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
)

_ADAPTED_FLAG = "_lfm25_lfm3_adaptation"


def model_types(config: Any) -> frozenset[str]:
    """The ``model_type`` values on a config and on its sub-configs."""
    seen: set[int] = set()
    found: set[str] = set()
    stack: list[Any] = [config]
    while stack:
        current = stack.pop()
        if current is None or id(current) in seen:
            continue
        seen.add(id(current))
        found.add(str(getattr(current, "model_type", "") or "").lower())
        stack.append(getattr(current, "text_config", None))
    found.discard("")
    return frozenset(found)


def default_lora_target_modules(
    types: Iterable[str],
    *,
    lfm2_defaults: Iterable[str] = (),
    fallback: Any = None,
) -> Any:
    """Unsloth's default LoRA targets for a model whose types are ``types``.

    LFM3 gets :data:`LFM3_LORA_TARGET_MODULES`; anything else gets whatever
    ``fallback`` returns, which is Unsloth's own decision.
    """
    kinds = {str(kind).lower() for kind in types}
    if kinds & LFM3_ADAPTED_TYPES:
        return list(LFM3_LORA_TARGET_MODULES)
    if fallback is not None:
        return fallback()
    return list(lfm2_defaults)


def adapt_unsloth(llama_module: Any) -> dict[str, Any]:
    """Make ``unsloth.models.llama`` treat LFM3 as it treats LFM2.

    Registers ``lfm3`` next to ``lfm2`` in Unsloth's model-type set and routes
    LFM3 configs to :data:`LFM3_LORA_TARGET_MODULES`. Calling it twice wraps
    nothing twice. It refuses to guess when Unsloth moves or renames its LFM2
    support, because a silent no-op would train the wrong modules again.
    """
    existing = getattr(llama_module, _ADAPTED_FLAG, None)
    if existing is not None:
        return dict(existing)
    missing = [
        name
        for name in (
            "_LFM2_MODEL_TYPES",
            "_LFM2_DEFAULT_TARGET_MODULES",
            "_default_lora_target_modules",
        )
        if not hasattr(llama_module, name)
    ]
    if missing:
        raise RuntimeError(
            "Unsloth's LFM2 support moved; this adaptation expected "
            f"{', '.join(missing)} in unsloth.models.llama. Read the installed "
            "Unsloth before training LFM3 with it."
        )
    previous = llama_module._default_lora_target_modules
    lfm2_defaults = tuple(llama_module._LFM2_DEFAULT_TARGET_MODULES)
    llama_module._LFM2_MODEL_TYPES = frozenset(llama_module._LFM2_MODEL_TYPES) | LFM3_ADAPTED_TYPES

    def _default_lora_target_modules(model: Any) -> list[str]:
        return default_lora_target_modules(
            model_types(getattr(model, "config", None)),
            lfm2_defaults=lfm2_defaults,
            fallback=lambda: previous(model),
        )

    _default_lora_target_modules.__name__ = "_default_lora_target_modules"
    _default_lora_target_modules.__doc__ = (
        "Unsloth's default LoRA targets, with LFM3 added by lfm25-embedding-trainer."
    )
    llama_module._default_lora_target_modules = _default_lora_target_modules
    report = {
        "lfm2_defaults": list(lfm2_defaults),
        "lfm3_targets": list(LFM3_LORA_TARGET_MODULES),
        "registered_types": sorted(llama_module._LFM2_MODEL_TYPES),
    }
    setattr(llama_module, _ADAPTED_FLAG, dict(report))
    return report


def target_coverage(
    named_modules: Iterable[tuple[str, Any]], targets: Iterable[str]
) -> dict[str, Any]:
    """Count modules carrying each target name, and name the targets that matched nothing."""
    wanted = set(targets)
    counts: dict[str, int] = {}
    for _, module in named_modules:
        for name in wanted:
            if getattr(module, name, None) is not None:
                counts[name] = counts.get(name, 0) + 1
    return {
        "counts": {name: counts.get(name, 0) for name in sorted(wanted)},
        "missing": sorted(wanted - set(counts)),
    }


def adapted_modules(named_modules: Iterable[tuple[str, Any]], base_tuner: Any) -> dict[str, int]:
    """Count adapter layers by target name, on a model that already has adapters.

    PEFT replaces the target module with the adapter, so the adapter's path in
    ``named_modules`` ends with the projection it adapts.
    """
    counts: dict[str, int] = {}
    for name, module in named_modules:
        if not isinstance(module, base_tuner):
            continue
        leaf = name.rsplit(".", 1)[-1]
        counts[leaf] = counts.get(leaf, 0) + 1
    return dict(sorted(counts.items()))

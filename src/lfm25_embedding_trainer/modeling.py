from __future__ import annotations

import ast
import copy
import inspect
import io
import shutil
import tokenize
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from types import MethodType
from typing import Any, Literal, cast

import numpy as np

PromptName = Literal["query", "document"]
PoolingMode = Literal["cls", "mean", "max", "lasttoken"]

DEFAULT_POOLING_MODE: PoolingMode = "cls"
REQUIRED_PROMPTS: tuple[str, ...] = ("query", "document")

POOLING_CONFIG_KEYS: dict[PoolingMode, str] = {
    "cls": "pooling_mode_cls_token",
    "mean": "pooling_mode_mean_tokens",
    "max": "pooling_mode_max_tokens",
    "lasttoken": "pooling_mode_lasttoken",
}
UNSUPPORTED_POOLING_CONFIG_KEYS = (
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
)
SHORTCONV_CLASS_NAMES = ("Lfm2ShortConv", "Lfm3ShortConv")


def is_shortconv_class(class_name: str) -> bool:
    """Return True for the LFM short-convolution module classes.

    LFM2.5 checkpoints ship ``Lfm2ShortConv`` and LFM3 ships
    ``Lfm3ShortConv``. Matching on the class name keeps the patch working
    across Transformers releases that expose only one of them.
    """
    return class_name in SHORTCONV_CLASS_NAMES or class_name.endswith("ShortConv")


def resolve_pooling_mode(
    config: Mapping[str, Any] | None,
    default: PoolingMode = DEFAULT_POOLING_MODE,
) -> PoolingMode:
    """Select the pooling mode declared by a Sentence Transformers pooling config.

    Both the legacy boolean keys and the modern ``pooling_mode`` key are
    understood, so a checkpoint packaged for last-token pooling and the
    LFM2.5 checkpoint's CLS pooling resolve the same way.
    """
    if not config:
        return default
    declared = config.get("pooling_mode")
    if isinstance(declared, (list, tuple)):
        raise ValueError("multi-mode pooling is not supported by this trainer")
    if isinstance(declared, str):
        if declared not in POOLING_CONFIG_KEYS:
            raise ValueError(
                f"unsupported pooling mode {declared!r}; "
                f"supported modes: {', '.join(sorted(POOLING_CONFIG_KEYS))}"
            )
        return cast(PoolingMode, declared)
    enabled = [mode for mode, key in POOLING_CONFIG_KEYS.items() if config.get(key)]
    if len(enabled) > 1:
        raise ValueError(f"pooling config enables several modes: {', '.join(sorted(enabled))}")
    if enabled:
        return enabled[0]
    unsupported = [key for key in UNSUPPORTED_POOLING_CONFIG_KEYS if config.get(key)]
    if unsupported:
        raise ValueError(f"unsupported pooling mode enabled: {', '.join(sorted(unsupported))}")
    return default


def _module_config(module: Any) -> dict[str, Any] | None:
    getter = getattr(module, "get_config_dict", None)
    if not callable(getter):
        return None
    config = getter()
    if not isinstance(config, dict):
        return None
    return config


def pooling_mode_from_model(model: Any) -> PoolingMode | None:
    """Return the pooling mode declared by a loaded Sentence Transformers model."""
    modules = getattr(model, "modules", None)
    if not callable(modules):
        return None
    for module in modules():
        config = _module_config(module)
        if config is None:
            continue
        if "pooling_mode" in config or any(key in config for key in POOLING_CONFIG_KEYS.values()):
            return resolve_pooling_mode(config)
    return None


def _patch_shortconv_seq_idx(model: Any) -> bool:
    """Adapt Liquid's pinned non-causal short-conv patch to Transformers 5.x.

    LFM2.5 checkpoints replace ``Lfm2ShortConv.slow_forward`` with a pinned
    implementation that predates the Transformers 5.x ``seq_idx`` argument, and
    Transformers 5.24+ renames ``past_key_values`` to ``cache``. The wrapper
    accepts both new-API keywords: ``seq_idx`` is forwarded only when the
    pinned signature consumes it, and ``cache`` is forwarded as
    ``past_key_values`` when that parameter exists or dropped when the pinned
    code consumes neither spelling. Saved checkpoints reload with the shipped
    ``seq_idx`` shim, so the wrapper also covers those signatures. LFM3 ships
    its own ``Lfm3ShortConv``, whose forward already accepts the new API and
    has no ``slow_forward`` to adapt, so those modules are left untouched and
    a checkpoint without short convolution is not an error.
    """
    shortconv_modules = [
        module for module in model.modules() if is_shortconv_class(type(module).__name__)
    ]
    patched = False
    for module in shortconv_modules:
        slow_forward = getattr(module, "slow_forward", None)
        if slow_forward is None:
            continue
        parameters = inspect.signature(slow_forward).parameters
        if "seq_idx" in parameters and "cache" in parameters:
            continue

        def compatible_slow_forward(
            self,
            *args,
            seq_idx=None,
            cache=None,
            _slow_forward=slow_forward,
            _accepts_seq_idx="seq_idx" in parameters,
            _accepts_cache="cache" in parameters,
            _accepts_past_key_values="past_key_values" in parameters,
            **kwargs,
        ):
            del self
            if seq_idx is not None and _accepts_seq_idx:
                kwargs["seq_idx"] = seq_idx
            if cache is not None and "past_key_values" not in kwargs:
                if _accepts_cache:
                    kwargs["cache"] = cache
                elif _accepts_past_key_values:
                    kwargs["past_key_values"] = cache
            return _slow_forward(*args, **kwargs)

        module.slow_forward = MethodType(compatible_slow_forward, module)
        patched = True
    return patched


def _source_offset(code: str, position: tuple[int, int]) -> int:
    lines = code.splitlines(keepends=True)
    return sum(len(line) for line in lines[: position[0] - 1]) + position[1]


def _signature_span(code: str, function: ast.FunctionDef) -> tuple[int, int]:
    tokens = list(tokenize.generate_tokens(io.StringIO(code).readline))
    function_index = next(
        (
            index
            for index, token in enumerate(tokens)
            if token.type == tokenize.NAME
            and token.string == "def"
            and token.start == (function.lineno, function.col_offset)
        ),
        None,
    )
    if function_index is None:
        raise ValueError("cannot locate the remote-code function signature")
    depth = 0
    opened = False
    for token in tokens[function_index:]:
        if token.type != tokenize.OP:
            continue
        if token.string in "([{":
            depth += 1
            opened = True
        elif token.string in ")]}":
            depth -= 1
        elif token.string == ":" and opened and depth == 0:
            return (
                _source_offset(code, tokens[function_index].start),
                _source_offset(code, token.end),
            )
    raise ValueError("cannot locate the end of the remote-code function signature")


def _copy_compatible_remote_code(source: Path | None, destination: Path) -> bool:
    """Copy a checkpoint's remote code, adding the Transformers 5.x ``seq_idx`` shim.

    Returns ``False`` when there is no remote code to ship, which is the case
    for a native Transformers checkpoint. Remote code that does not define the
    LFM2 bidirectional helper is copied unchanged.
    """
    if source is None or not source.exists():
        return False
    code = source.read_text(encoding="utf-8")
    try:
        tree = ast.parse(code, filename=str(source))
    except SyntaxError as exc:
        raise ValueError(f"cannot parse remote code at {source}") from exc
    functions = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.FunctionDef) and node.name == "_noncausal_shortconv_forward"
    ]
    if len(functions) > 1:
        raise ValueError(
            "remote code must define at most one _noncausal_shortconv_forward function"
        )
    if not functions:
        shutil.copyfile(source, destination)
        return True
    function = functions[0]
    parameters = {
        argument.arg
        for argument in (function.args.posonlyargs + function.args.args + function.args.kwonlyargs)
    }
    if "seq_idx" not in parameters:
        patched_args = copy.deepcopy(function.args)
        patched_args.kwonlyargs.append(ast.arg(arg="seq_idx"))
        patched_args.kw_defaults.append(ast.Constant(value=None))
        signature_node = ast.FunctionDef(
            name=function.name,
            args=patched_args,
            body=[ast.Pass()],
            decorator_list=[],
            returns=copy.deepcopy(function.returns),
            type_comment=None,
        )
        signature = ast.unparse(ast.fix_missing_locations(signature_node)).splitlines()[0]
        start, end = _signature_span(code, function)
        code = code[:start] + signature + code[end:]
        try:
            ast.parse(code, filename=str(destination))
        except SyntaxError as exc:
            raise ValueError(
                "cannot add Transformers 5.x seq_idx compatibility; "
                "review and pin the LFM2 remote-code revision"
            ) from exc
    destination.write_text(code, encoding="utf-8")
    return True


def remote_code_source(model_class: type) -> Path | None:
    """Return the remote-code file backing a model class.

    Native Transformers classes live inside the ``transformers`` package and
    carry no remote code, so ``None`` is returned for them.
    """
    module_name = getattr(model_class, "__module__", "")
    if module_name == "transformers" or module_name.startswith("transformers."):
        return None
    try:
        file = inspect.getfile(model_class)
    except (OSError, TypeError):
        return None
    return Path(file)


def _ship_remote_code(model_class: type, directory: Path) -> list[Path]:
    """Copy the checkpoint's remote code into the saved directory.

    Native Transformers checkpoints carry no remote code, so nothing is
    copied. A remote module can import sibling modules (LFM3 imports
    ``lfm3_conv``), so every Python file beside the loaded module ships with
    the saved checkpoint.
    """
    source = remote_code_source(model_class)
    if source is None:
        return []
    directory.mkdir(parents=True, exist_ok=True)
    shipped: list[Path] = []
    for remote_file in sorted(source.parent.glob("*.py")):
        if remote_file.name.startswith("_"):
            continue
        destination = directory / remote_file.name
        if remote_file.name == source.name:
            if not _copy_compatible_remote_code(remote_file, destination):
                continue
        else:
            shutil.copyfile(remote_file, destination)
        shutil.copystat(remote_file, destination)
        shipped.append(destination)
    return shipped


def resolve_device(requested: str) -> str:
    import torch

    if requested != "auto":
        return requested
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def device_type(device: str) -> str:
    """Return the accelerator type for an optionally indexed device string."""
    return device.partition(":")[0]


def accelerator_backend(torch_module: Any, device: str) -> str:
    """Return the physical accelerator while retaining PyTorch's device spelling.

    PyTorch intentionally exposes ROCm devices through the ``cuda`` API. The
    distinction is still useful for receipts and backend-specific safe defaults.
    """
    if device_type(device) == "cuda" and getattr(torch_module.version, "hip", None):
        return "rocm"
    return device_type(device)


FP16_DTYPE_NAME = "torch.float16"


def resolve_load_dtype(config: Any, device_type: str, torch_module: Any) -> Any | None:
    """Return the dtype the encoder has to load its weights in.

    The packaged base model and every saved checkpoint are bf16, so an fp16
    run has to load the weights in fp16: the fp16 GradScaler cannot unscale
    bf16 gradients. Every other precision keeps the checkpoint's native dtype.
    """
    # bf16_mixed keeps fp32 master weights and casts inside autocast.
    if getattr(config, "precision", None) == "bf16_mixed":
        return torch_module.float32 if device_type == "cuda" else None
    if getattr(config, "precision", None) != "fp16":
        return None
    if device_type != "cuda":
        return None
    return torch_module.float16


TRAINABLE_MODULES: tuple[str, ...] = ("all", "no_conv")


def apply_trainable_modules(model: Any, train_modules: str) -> int:
    """Freeze the parameters a training arm leaves alone, and count them.

    ``no_conv`` freezes the conv blocks, 12.6 percent of the LFM3 parameters,
    almost none of which is the depthwise kernel. Frozen parameters get no
    gradient and no optimizer state.
    """
    if train_modules not in TRAINABLE_MODULES:
        raise ValueError(
            f"unknown train_modules {train_modules!r}; supported: {', '.join(TRAINABLE_MODULES)}"
        )
    frozen = 0
    if train_modules == "no_conv":
        for name, parameter in model.named_parameters():
            if ".conv." in name:
                parameter.requires_grad_(False)
                frozen += 1
    return frozen


LORA_TARGETS: tuple[str, ...] = (
    "q_proj",
    "k_proj",
    "v_proj",
    "o_proj",
    "in_proj",
    "out_proj",
    "w1",
    "w2",
    "w3",
    "gate_proj",
    "up_proj",
    "down_proj",
)


def apply_lora(transformer: Any, rank: int, alpha: int, dropout: float) -> tuple[Any, int, int]:
    """Wrap a transformer with LoRA adapters on every projection it has.

    Returns the wrapped model and its trainable and total parameter counts.
    The target names are the ones this repository already measured on LFM3.
    """
    try:
        from peft import LoraConfig, get_peft_model
    except ImportError as exc:  # pragma: no cover - depends on the runtime
        raise RuntimeError("lora_r needs the peft package on the runtime") from exc
    targets = sorted(
        {
            name.rsplit(".", 1)[-1]
            for name, module in transformer.named_modules()
            if type(module).__name__ == "Linear" and name.rsplit(".", 1)[-1] in LORA_TARGETS
        }
    )
    if not targets:
        raise RuntimeError(f"no LoRA target module found; looked for {LORA_TARGETS}")
    wrapped = get_peft_model(
        transformer,
        LoraConfig(
            r=rank,
            lora_alpha=alpha,
            lora_dropout=dropout,
            target_modules=targets,
            bias="none",
        ),
    )
    trainable = sum(p.numel() for p in wrapped.parameters() if p.requires_grad)
    total = sum(p.numel() for p in wrapped.parameters())
    return wrapped, trainable, total


def convert_to_float8(model: Any) -> int:
    """Swap the linear layers for torchao float8 training layers.

    Returns the number of layers converted. torchao renamed its entry point:
    0.10 exports ``convert_to_float8_training`` and no longer exports
    ``swap_linear_with_float8_linear``, so both names are accepted. Whether the
    device can run them is for the first step to prove.
    """
    try:
        import torchao.float8 as float8
    except ImportError as exc:
        raise RuntimeError(
            f"precision fp8 needs the torchao package on the runtime ({exc}); "
            "install it or use bf16"
        ) from exc
    if hasattr(float8, "convert_to_float8_training"):
        float8.convert_to_float8_training(model)
    else:
        float8.swap_linear_with_float8_linear(model, enable_e4m3=True, enable_e5m2=False)
    return sum(1 for module in model.modules() if "Float8Linear" in type(module).__name__)


def _dtype_matches(dtype: Any, expected: Any) -> bool:
    """Compare two dtypes by value first and by name second."""
    if dtype == expected:
        return True
    return str(dtype) == str(expected)


def enforce_precision_dtypes(
    config: Any,
    parameters: Iterable[Any],
    expected_dtype: Any = None,
) -> None:
    """Raise when fp16 training would run on parameters that are not fp16.

    bf16 weights produce bf16 gradients, and the fp16 GradScaler cannot
    unscale those, so torch fails deep inside the optimizer step. This guard
    names the offending dtype and the fix instead.
    """
    if getattr(config, "precision", None) != "fp16":
        return
    expected = FP16_DTYPE_NAME if expected_dtype is None else expected_dtype
    mismatched = sorted(
        {
            str(getattr(parameter, "dtype", ""))
            for parameter in parameters
            if not _dtype_matches(getattr(parameter, "dtype", None), expected)
        }
    )
    if not mismatched:
        return
    raise ValueError(
        f"precision='fp16' requires fp16 parameters, but the encoder holds "
        f"{', '.join(mismatched)} parameters; construct EmbeddingEncoder with "
        f"load_dtype=torch.float16 so the weights and the gradients are fp16"
    )


def load_sentence_transformer(
    model_id: str,
    *,
    revision: str,
    device: str,
    loader: Any,
    load_dtype: Any | None = None,
) -> Any:
    """Build the SentenceTransformer, optionally loading the weights in ``load_dtype``.

    ``load_dtype`` reaches the Hugging Face loader as ``dtype``, which
    transformers 5.x accepts on ``from_pretrained``. Without it the checkpoint
    keeps its native dtype, which is what the bf16 checkpoints need.
    """
    model_kwargs: dict[str, Any] = {
        # transformers 5.x asks the kernels package to swap LFM3's conv
        # layers for a fused kernel whose forward signature does not match,
        # and raises when the package is absent. Stay on the eager path.
        "use_kernels": False,
    }
    if load_dtype is not None:
        model_kwargs["dtype"] = load_dtype
    return loader(
        model_id,
        revision=revision,
        trust_remote_code=True,
        device=device,
        model_kwargs=model_kwargs,
        config_kwargs={"use_kernels": False},
    )


class EmbeddingEncoder:
    """Prompt-aware embedding checkpoint with a configurable pooling mode.

    ``load_dtype`` overrides the checkpoint's native dtype at load time. It
    stays ``None`` for the bf16 checkpoints, whose native dtype already is the
    dtype the trainer wants.
    """

    def __init__(
        self,
        model_id: str,
        revision: str = "main",
        device: str = "auto",
        pooling_mode: PoolingMode | None = None,
        required_prompts: Sequence[str] = REQUIRED_PROMPTS,
        load_dtype: Any | None = None,
    ) -> None:
        import torch
        from sentence_transformers import SentenceTransformer

        self.torch = torch
        self.device = resolve_device(device)
        self.device_type = device_type(self.device)
        self.accelerator = accelerator_backend(torch, self.device)
        self.model = load_sentence_transformer(
            model_id,
            revision=revision,
            device=self.device,
            loader=SentenceTransformer,
            load_dtype=load_dtype,
        )
        _patch_shortconv_seq_idx(self.model)
        maximum_length = self.model.max_seq_length
        if maximum_length is None:
            raise ValueError("embedding checkpoint does not declare a maximum sequence length")
        self.maximum_length = maximum_length
        detected_pooling = pooling_mode_from_model(self.model)
        if (
            pooling_mode is not None
            and detected_pooling is not None
            and pooling_mode != detected_pooling
        ):
            raise ValueError(
                f"requested pooling mode {pooling_mode!r} does not match "
                f"the checkpoint's {detected_pooling!r}"
            )
        self.pooling_mode: PoolingMode = pooling_mode or detected_pooling or DEFAULT_POOLING_MODE
        missing_prompts = set(required_prompts).difference(self.model.prompts)
        if missing_prompts:
            missing = ", ".join(sorted(missing_prompts))
            raise ValueError(
                f"model is not a prompt-aware embedding checkpoint; missing prompts: {missing}"
            )

    def encode_torch(
        self,
        texts: list[str],
        max_length: int = 512,
        prompt_name: PromptName = "document",
    ):
        if max_length > self.maximum_length:
            raise ValueError(
                f"max_length {max_length} exceeds the checkpoint limit {self.maximum_length}"
            )
        self.model.max_seq_length = max_length
        features = self.model.preprocess(
            cast(list[Any], texts), prompt=self.model.prompts[prompt_name]
        )
        features = {
            key: value.to(self.device) if isinstance(value, self.torch.Tensor) else value
            for key, value in features.items()
        }
        embeddings = self.model(features)["sentence_embedding"]
        return self.torch.nn.functional.normalize(embeddings, p=2, dim=1)

    def encode(
        self,
        texts: list[str],
        max_length: int = 512,
        prompt_name: PromptName = "document",
    ) -> np.ndarray:
        self.model.eval()
        with self.torch.inference_mode():
            return (
                self.encode_torch(texts, max_length=max_length, prompt_name=prompt_name)
                .float()
                .cpu()
                .numpy()
            )

    def attach_lora(self, rank: int, alpha: int, dropout: float) -> tuple[int, int]:
        """Put LoRA adapters on the transformer and return (trainable, total)."""
        wrapped, trainable, total = apply_lora(self.model[0].auto_model, rank, alpha, dropout)
        self.model[0].auto_model = wrapped
        return trainable, total

    def merge_lora(self) -> None:
        """Fold the adapters into the base weights so the model saves plain."""
        module = self.model[0].auto_model
        # PEFT names the wrapper after the task, e.g. PeftModelForFeatureExtraction.
        if not type(module).__name__.startswith("PeftModel") or not hasattr(
            module, "merge_and_unload"
        ):
            raise ValueError("merge_lora called on a model without LoRA adapters")
        self.model[0].auto_model = module.merge_and_unload()

    def save(self, directory: Path) -> None:
        directory.mkdir(parents=True, exist_ok=True)
        if type(self.model[0].auto_model).__name__.startswith("PeftModel"):
            # This trainer cannot resume an adapter checkpoint, and shipping
            # the wrapper's class as remote code would produce a broken model.
            raise ValueError(
                "a LoRA model must be merged with merge_lora() before it is saved; "
                "mid-run checkpoints are not supported for LoRA arms"
            )
        # Training may deliberately truncate batches below the architecture limit.
        # Do not persist that transient value as the checkpoint's maximum length.
        self.model.max_seq_length = self.maximum_length
        # save_pretrained leaves the model in evaluation mode. A training loop
        # that keeps going after a checkpoint would then run without gradient
        # checkpointing: measured on 2026-12-12, 12.9 GiB per step before the
        # save and an out-of-memory failure after it. Saving must not change
        # the mode.
        was_training = self.model.training
        self.model.save_pretrained(str(directory), safe_serialization=True)
        _ship_remote_code(self.model[0].auto_model.__class__, directory)
        if was_training and not self.model.training:
            self.model.train()

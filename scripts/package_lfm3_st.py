#!/usr/bin/env python3
"""Package a causal-LM checkpoint as a Sentence Transformers embedding layout.

A base language-model checkpoint (LFM3-1.7B-Base) is a plain Transformers
repository: it has no ``modules.json``, no pooling module and no prompt
configuration, so Sentence Transformers cannot load it as an embedding model.
This script writes the Sentence Transformers layout around such a checkpoint.

The checkpoint's own files are symlinked, never copied, so a multi-gigabyte
checkpoint is served from the packaged directory without duplicating it. Only
the five layout files are generated:

``modules.json``
    the module list (Transformer, Pooling, Normalize)
``1_Pooling/config.json``
    the pooling mode, ``pooling_mode_lasttoken`` for causal checkpoints
``2_Normalize/config.json``
    the unit-normalization module
``config_sentence_transformers.json``
    the prompt names used by the trainer (``query`` and ``document``)
``sentence_bert_config.json``
    the module configuration, including the maximum sequence length

The blueprint is the Qwen3-Embedding-8B layout on this machine:
``/Users/kearm/models/qwen-teachers/Qwen3-Embedding-8B``.

Example:
    python scripts/package_lfm3_st.py \\
        /home/kearm/models/LFM3-1.7B-Base \\
        /home/kearm/models/LFM3-1.7B-Base-st \\
        2048
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

GENERATED_FILES = (
    "modules.json",
    "1_Pooling/config.json",
    "2_Normalize/config.json",
    "config_sentence_transformers.json",
    "sentence_bert_config.json",
)
POOLING_MODES = ("cls", "mean", "max", "lasttoken")
POOLING_CONFIG_KEYS = {
    "cls": "pooling_mode_cls_token",
    "mean": "pooling_mode_mean_tokens",
    "max": "pooling_mode_max_tokens",
    "lasttoken": "pooling_mode_lasttoken",
}
UNSUPPORTED_POOLING_CONFIG_KEYS = (
    "pooling_mode_mean_sqrt_len_tokens",
    "pooling_mode_weightedmean_tokens",
)
WEIGHT_SUFFIXES = (".safetensors", ".bin")
DEFAULT_QUERY_PROMPT = "query: "
DEFAULT_DOCUMENT_PROMPT = "document: "
DEFAULT_MAX_SEQ_LENGTH = 512


def pooling_config(embedding_dimension: int, pooling_mode: str) -> dict[str, Any]:
    """Return the ``1_Pooling`` configuration for one pooling mode."""
    if pooling_mode not in POOLING_MODES:
        raise ValueError(
            f"unsupported pooling mode {pooling_mode!r}; supported modes: "
            f"{', '.join(POOLING_MODES)}"
        )
    config: dict[str, Any] = {"word_embedding_dimension": embedding_dimension}
    for mode, key in POOLING_CONFIG_KEYS.items():
        config[key] = mode == pooling_mode
    for key in UNSUPPORTED_POOLING_CONFIG_KEYS:
        config[key] = False
    config["include_prompt"] = True
    return config


def modules_config() -> list[dict[str, Any]]:
    """Return the Sentence Transformers module list for an embedding model."""
    return [
        {"idx": 0, "name": "0", "path": "", "type": "sentence_transformers.models.Transformer"},
        {
            "idx": 1,
            "name": "1",
            "path": "1_Pooling",
            "type": "sentence_transformers.models.Pooling",
        },
        {
            "idx": 2,
            "name": "2",
            "path": "2_Normalize",
            "type": "sentence_transformers.models.Normalize",
        },
    ]


def sentence_transformers_config(
    query_prompt: str = DEFAULT_QUERY_PROMPT,
    document_prompt: str = DEFAULT_DOCUMENT_PROMPT,
) -> dict[str, Any]:
    """Return the model-level configuration, including the trainer's prompts."""
    return {
        "model_type": "SentenceTransformer",
        "prompts": {"query": query_prompt, "document": document_prompt},
        "default_prompt_name": None,
        "similarity_fn_name": "cosine",
    }


def sentence_bert_config(max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH) -> dict[str, Any]:
    """Return the transformer module configuration for the packaged layout."""
    return {"max_seq_length": max_seq_length, "do_lower_case": False}


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def link_source_files(source: Path, destination: Path, force: bool = False) -> list[str]:
    """Symlink the checkpoint's files into the packaged directory.

    The links are relative, so the packaged directory keeps working while the
    checkpoint stays where it is. No file content is copied.
    """
    linked: list[str] = []
    for entry in sorted(source.iterdir()):
        if not entry.is_file() or entry.name.startswith("."):
            continue
        if entry.name in GENERATED_FILES:
            continue
        link = destination / entry.name
        if link.exists() or link.is_symlink():
            if not force:
                raise FileExistsError(f"{link} already exists; pass --force to replace it")
            link.unlink()
        link.symlink_to(os.path.relpath(entry, destination))
        linked.append(entry.name)
    return linked


def build_package(
    source: Path,
    destination: Path,
    embedding_dimension: int,
    *,
    pooling_mode: str = "lasttoken",
    max_seq_length: int = DEFAULT_MAX_SEQ_LENGTH,
    query_prompt: str = DEFAULT_QUERY_PROMPT,
    document_prompt: str = DEFAULT_DOCUMENT_PROMPT,
    force: bool = False,
) -> dict[str, Any]:
    """Build the Sentence Transformers layout for one causal-LM checkpoint."""
    source = source.expanduser().resolve()
    destination = destination.expanduser().resolve()
    if not source.is_dir():
        raise NotADirectoryError(f"source checkpoint directory does not exist: {source}")
    if destination == source:
        raise ValueError("destination must differ from the source checkpoint directory")
    if embedding_dimension < 1:
        raise ValueError("embedding dimension must be positive")
    if max_seq_length < 1:
        raise ValueError("maximum sequence length must be positive")
    if not (source / "config.json").is_file():
        raise FileNotFoundError(f"source checkpoint has no config.json: {source}")
    weights = [
        entry
        for entry in sorted(source.iterdir())
        if entry.is_file() and entry.name.endswith(WEIGHT_SUFFIXES)
    ]
    if not weights:
        raise FileNotFoundError(f"source checkpoint has no weight files: {source}")
    if destination.exists() and any(destination.iterdir()) and not force:
        raise FileExistsError(
            f"destination is not empty: {destination}; pass --force to replace it"
        )

    destination.mkdir(parents=True, exist_ok=True)
    linked = link_source_files(source, destination, force=force)
    _write_json(destination / "modules.json", modules_config())
    _write_json(
        destination / "1_Pooling" / "config.json",
        pooling_config(embedding_dimension, pooling_mode),
    )
    _write_json(destination / "2_Normalize" / "config.json", {})
    _write_json(
        destination / "config_sentence_transformers.json",
        sentence_transformers_config(query_prompt, document_prompt),
    )
    _write_json(
        destination / "sentence_bert_config.json",
        sentence_bert_config(max_seq_length),
    )
    return {
        "source": str(source),
        "destination": str(destination),
        "embedding_dimension": embedding_dimension,
        "pooling_mode": pooling_mode,
        "max_seq_length": max_seq_length,
        "linked": linked,
        "generated": list(GENERATED_FILES),
    }


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Package a causal-LM checkpoint as a Sentence Transformers layout.",
    )
    parser.add_argument("source", type=Path, help="causal-LM checkpoint directory")
    parser.add_argument("destination", type=Path, help="Sentence Transformers directory to build")
    parser.add_argument(
        "embedding_dimension",
        type=int,
        help="embedding width of the checkpoint, for example 2048",
    )
    parser.add_argument(
        "--pooling-mode",
        choices=POOLING_MODES,
        default="lasttoken",
        help="pooling mode written to 1_Pooling/config.json (default: lasttoken)",
    )
    parser.add_argument(
        "--max-seq-length",
        type=int,
        default=DEFAULT_MAX_SEQ_LENGTH,
        help="maximum sequence length written to sentence_bert_config.json",
    )
    parser.add_argument("--query-prompt", default=DEFAULT_QUERY_PROMPT)
    parser.add_argument("--document-prompt", default=DEFAULT_DOCUMENT_PROMPT)
    parser.add_argument(
        "--force",
        action="store_true",
        help="replace an existing non-empty destination",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    try:
        report = build_package(
            args.source,
            args.destination,
            args.embedding_dimension,
            pooling_mode=args.pooling_mode,
            max_seq_length=args.max_seq_length,
            query_prompt=args.query_prompt,
            document_prompt=args.document_prompt,
            force=args.force,
        )
    except (FileExistsError, FileNotFoundError, NotADirectoryError, ValueError) as exc:
        raise SystemExit(f"error: {exc}") from exc
    print(f"packaged {report['source']} -> {report['destination']}")
    print(f"pooling mode: {report['pooling_mode']}")
    print("linked (not copied):")
    for name in report["linked"]:
        print(f"  {name}")
    print("generated:")
    for name in report["generated"]:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

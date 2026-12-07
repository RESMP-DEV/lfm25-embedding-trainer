#!/usr/bin/env python3
"""Mix several datasets into one trainer pair file and write a document-disjoint split.

The script takes one or more dataset specs and a proportion per dataset:

    scripts/build_training_mix.py \
        --dataset fable=hf:RESMP-DEV/Fable-GPT-5.5-Distillation-Traces:train \
        --dataset msmarco=hf:sentence-transformers/msmarco:train \
        --proportion fable=0.6 --proportion msmarco=0.4 \
        --output-dir build/mix --fractions 0.8 0.1 0.1 --seed 7

A spec is either ``name=path.jsonl`` for a local file,
``name=path.parquet`` or ``name=directory`` for a local parquet corpus, or
``name=hf:org/dataset[:split][:limit]`` for a Hugging Face dataset. Every row of
every spec is normalized into the trainer pair schema, the normalized rows of
one dataset are written as an intermediate pairs file, the rows are then
sampled to the stated proportions, and the sample is split into train, dev and
test with the repository splitter, which keeps every document identity, every
document group and every query identity inside one partition.

A parquet spec is read with pyarrow, which is not a dependency of this
repository. The rows are streamed one batch at a time, so a shard is never held
in memory as a whole. A directory spec reads every parquet file under it in
sorted order, and the mix report records how many files were read.

The mix report records the per-source input rows, kept rows and final counts,
the proportions, the split fractions and the seed, so a later audit can tell
what the mix was made of. The source name of every row is the name the
operator gave the dataset, which is what makes a mix auditable by source.

The script downloads nothing beyond what an ``hf:`` spec names. A ``--dry-run``
reports what would be built and writes no file at all.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import importlib
import json
import math
import sys
from collections import Counter
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import closing
from dataclasses import dataclass, field, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

try:
    from lfm25_embedding_trainer.data import read_jsonl
    from lfm25_embedding_trainer.datasets import (
        NORMALIZERS,
        UnknownNormalizerError,
        normalize_row,
        resolve_normalizer,
        suggest_normalizer,
    )
    from lfm25_embedding_trainer.splitting import (
        DEFAULT_SEED,
        PARTITIONS,
        plan_split,
        split_pairs,
    )
except ModuleNotFoundError:  # pragma: no cover - source checkout without an install
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from lfm25_embedding_trainer.data import read_jsonl
    from lfm25_embedding_trainer.datasets import (
        NORMALIZERS,
        UnknownNormalizerError,
        normalize_row,
        resolve_normalizer,
        suggest_normalizer,
    )
    from lfm25_embedding_trainer.splitting import (
        DEFAULT_SEED,
        PARTITIONS,
        plan_split,
        split_pairs,
    )

MIX_REPORT_NAME = "mix-report.json"
MIX_PAIRS_NAME = "mix.jsonl"
INTERMEDIATE_DIRECTORY = "intermediate"
PARQUET_BATCH_ROWS = 1024


class MixError(RuntimeError):
    """Raised when the mix cannot be built."""


class MissingDatasetLibraryError(MixError):
    """Raised when a Hugging Face dataset is requested without the datasets library."""


class MissingPyarrowLibraryError(MixError):
    """Raised when a parquet dataset is requested without the pyarrow library."""


@dataclass(frozen=True)
class DatasetSpec:
    """One parsed dataset spec of the mix."""

    name: str
    kind: str
    location: str
    split: str | None = None
    limit: int | None = None
    normalizer: str | None = None

    def to_dict(self) -> dict[str, Any]:
        """Return the spec as it is recorded in the mix report."""
        return {
            "name": self.name,
            "kind": self.kind,
            "location": self.location,
            "split": self.split,
            "limit": self.limit,
            "normalizer": self.normalizer,
        }


@dataclass
class SourceStats:
    """The counters of one dataset of the mix."""

    spec: DatasetSpec
    normalizer: str
    input_files: int = 0
    input_rows: int = 0
    kept_rows: int = 0
    rejected_rows: int = 0
    requested_rows: int = 0
    target_rows: int = 0
    selected_rows: int = 0
    shortfall: int = 0
    intermediate_path: Path | None = None
    final_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the counters as they are recorded in the mix report."""
        return {
            "spec": self.spec.to_dict(),
            "normalizer": self.normalizer,
            "input_files": self.input_files,
            "input_rows": self.input_rows,
            "kept_rows": self.kept_rows,
            "rejected_rows": self.rejected_rows,
            "requested_rows": self.requested_rows,
            "target_rows": self.target_rows,
            "selected_rows": self.selected_rows,
            "shortfall": self.shortfall,
            "final_counts": dict(sorted(self.final_counts.items())),
        }


def _parse_spec(text: str) -> DatasetSpec:
    """Parse one ``name=spec`` argument into a dataset spec."""
    name, separator, location = text.partition("=")
    if not separator:
        raise MixError(
            f"dataset spec {text!r} must be written as name=path.jsonl or name=hf:org/dataset"
        )
    name = name.strip()
    location = location.strip()
    if not name or not location:
        raise MixError(f"dataset spec {text!r} needs both a name and a location")
    if location.startswith("hf:"):
        return _parse_hf_spec(name, location[3:])
    if _is_parquet_location(location):
        return DatasetSpec(name=name, kind="parquet", location=location)
    return DatasetSpec(name=name, kind="jsonl", location=location)


def _is_parquet_location(location: str) -> bool:
    """Return True when a local location names parquet data.

    A location is parquet when it names a parquet file by its suffix or when it
    names a directory, because a directory is read as the parquet shards under
    it.
    """
    if location.lower().endswith(".parquet"):
        return True
    return Path(location).is_dir()


def _parse_hf_spec(name: str, remainder: str) -> DatasetSpec:
    """Parse the ``org/dataset[:split][:limit]`` part of a Hugging Face spec."""
    parts = remainder.split(":")
    repo_id = parts[0].strip()
    if not repo_id:
        raise MixError(f"dataset spec for {name!r} names no Hugging Face repository")
    split: str | None = None
    limit: int | None = None
    if len(parts) > 1 and parts[1].strip():
        if parts[1].strip().isdigit():
            limit = int(parts[1].strip())
            if len(parts) > 2 and parts[2].strip():
                split = parts[2].strip()
        else:
            split = parts[1].strip()
            if len(parts) > 2 and parts[2].strip():
                limit = int(parts[2].strip())
    if limit is not None and limit < 1:
        raise MixError(f"dataset spec for {name!r} has a limit below one")
    return DatasetSpec(name=name, kind="hf", location=repo_id, split=split, limit=limit)


def _parse_proportions(values: Sequence[str], names: Sequence[str]) -> dict[str, float]:
    """Parse the ``name=weight`` proportion arguments of the mix."""
    weights: dict[str, float] = {}
    for value in values:
        name, separator, weight = value.partition("=")
        if not separator:
            raise MixError(f"proportion {value!r} must be written as name=weight")
        name = name.strip()
        if name not in names:
            raise MixError(
                f"proportion names unknown dataset {name!r}; "
                f"known datasets: {', '.join(sorted(names))}"
            )
        if name in weights:
            raise MixError(f"proportion for {name!r} is given twice")
        try:
            parsed = float(weight)
        except ValueError as exc:
            raise MixError(f"proportion {value!r} is not a number") from exc
        if parsed < 0:
            raise MixError(f"proportion {value!r} is negative")
        weights[name] = parsed
    missing = [name for name in names if name not in weights]
    if missing:
        raise MixError(f"no proportion given for: {', '.join(sorted(missing))}")
    if sum(weights.values()) <= 0:
        raise MixError("the proportions must not all be zero")
    return weights


def _parse_overrides(values: Sequence[str], names: Sequence[str]) -> dict[str, str]:
    """Parse the ``name=normalizer`` overrides of the mix."""
    overrides: dict[str, str] = {}
    for value in values:
        name, separator, normalizer = value.partition("=")
        if not separator:
            raise MixError(f"normalizer override {value!r} must be written as name=normalizer")
        name = name.strip()
        if name not in names:
            raise MixError(
                f"normalizer override names unknown dataset {name!r}; "
                f"known datasets: {', '.join(sorted(names))}"
            )
        overrides[name] = normalizer.strip()
    return overrides


def _parse_limits(values: Sequence[str], names: Sequence[str]) -> dict[str, int]:
    """Parse the ``name=count`` input row limits of the mix."""
    limits: dict[str, int] = {}
    for value in values:
        name, separator, count = value.partition("=")
        if not separator:
            raise MixError(f"limit {value!r} must be written as name=count")
        name = name.strip()
        if name not in names:
            raise MixError(
                f"limit names unknown dataset {name!r}; known datasets: {', '.join(sorted(names))}"
            )
        try:
            parsed = int(count)
        except ValueError as exc:
            raise MixError(f"limit {value!r} is not a number") from exc
        if parsed < 1:
            raise MixError(f"limit {value!r} is below one")
        limits[name] = parsed
    return limits


def _parse_fractions(values: Sequence[float]) -> tuple[float, float, float]:
    """Validate the train, dev and test fractions of the split."""
    if len(values) != 3:
        raise MixError("the fractions need exactly three values for train, dev and test")
    train_ratio, dev_ratio, test_ratio = (float(value) for value in values)
    if min(train_ratio, dev_ratio, test_ratio) < 0:
        raise MixError("the fractions must not be negative")
    total = train_ratio + dev_ratio + test_ratio
    if abs(total - 1.0) > 1e-9:
        raise MixError(f"the fractions must sum to 1.0, got {total!r}")
    return train_ratio, dev_ratio, test_ratio


def _iter_jsonl_rows(path: Path, limit: int | None) -> Iterator[dict[str, Any]]:
    """Stream the rows of a local JSONL dataset file."""
    if not path.is_file():
        raise MixError(f"dataset file not found: {path}")
    for count, row in enumerate(read_jsonl(path), start=1):
        yield row
        if limit is not None and count >= limit:
            return


def _require_pyarrow() -> Any:
    """Import the pyarrow parquet module, naming it when it is missing."""
    try:
        return importlib.import_module("pyarrow.parquet")
    except ModuleNotFoundError as exc:
        if exc.name is not None and not exc.name.startswith("pyarrow"):
            raise
        raise MissingPyarrowLibraryError(
            "the 'pyarrow' package is required to read a parquet dataset spec; "
            "install it with 'uv pip install pyarrow', it is deliberately not a "
            "dependency of this repository"
        ) from exc


def _parquet_files(location: str) -> list[Path]:
    """Return the parquet files of one location, sorted by path.

    A file location is the one file, a directory location is every parquet file
    under it, sorted so that a directory always reads in the same order.
    """
    path = Path(location)
    if path.is_file():
        return [path]
    if path.is_dir():
        files = sorted(candidate for candidate in path.rglob("*.parquet") if candidate.is_file())
        if not files:
            raise MixError(f"no parquet files found under {path}")
        return files
    raise MixError(f"dataset file not found: {path}")


def _iter_parquet_rows(files: Sequence[Path], limit: int | None) -> Iterator[dict[str, Any]]:
    """Stream the rows of parquet files, one batch at a time.

    The rows are read in batches, so a shard is never held in memory as a
    whole, and the limit counts the rows of every file of the location, not the
    rows of one file.
    """
    parquet = _require_pyarrow()
    count = 0
    for path in files:
        with closing(parquet.ParquetFile(path)) as handle:
            for batch in handle.iter_batches(batch_size=PARQUET_BATCH_ROWS):
                for row in batch.to_pylist():
                    yield row
                    count += 1
                    if limit is not None and count >= limit:
                        return


def _require_datasets() -> Any:
    """Import the datasets library, naming it when it is missing."""
    try:
        return importlib.import_module("datasets")
    except ModuleNotFoundError as exc:
        raise MissingDatasetLibraryError(
            "the 'datasets' package is required to read a hf: dataset spec; "
            "install it with 'uv add datasets'"
        ) from exc


def _iter_hf_rows(repo_id: str, split: str | None, limit: int | None) -> Iterator[dict[str, Any]]:
    """Stream the rows of a Hugging Face dataset."""
    module = _require_datasets()
    load_dataset = module.load_dataset
    try:
        dataset = load_dataset(repo_id, split=split, streaming=True)
    except Exception:
        # Streaming is an optimization, so a dataset that cannot stream is read
        # in full instead of failing the mix.
        dataset = load_dataset(repo_id, split=split)
    streams = list(dataset.items()) if hasattr(dataset, "items") else [(split or "train", dataset)]
    count = 0
    for _name, stream in streams:
        for row in stream:
            yield dict(row)
            count += 1
            if limit is not None and count >= limit:
                return


def _iter_rows(spec: DatasetSpec, files: Sequence[Path] | None = None) -> Iterator[dict[str, Any]]:
    """Stream the rows of one dataset spec.

    The files of a parquet spec are resolved by the caller, so the mix report
    can record how many of them were read without walking the location twice.
    """
    if spec.kind == "hf":
        yield from _iter_hf_rows(spec.location, spec.split, spec.limit)
        return
    if spec.kind == "parquet":
        parquet_files = list(files) if files is not None else _parquet_files(spec.location)
        yield from _iter_parquet_rows(parquet_files, spec.limit)
        return
    yield from _iter_jsonl_rows(Path(spec.location), spec.limit)


def _row_digest(row: Mapping[str, Any], source: str, seed: int) -> str:
    """Return the stable digest that decides the sampling order of one row."""
    payload = json.dumps(row, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return hashlib.blake2b(f"{seed}|{source}|{payload}".encode(), digest_size=16).hexdigest()


def _select_rows(
    rows: Iterable[Mapping[str, Any]],
    source: str,
    count: int,
    seed: int,
) -> list[dict[str, Any]]:
    """Return the rows with the smallest digests, so the choice never depends on order."""
    if count <= 0:
        return []
    heap: list[tuple[int, int, str, dict[str, Any]]] = []
    for index, row in enumerate(rows):
        digest = _row_digest(row, source, seed)
        value = -int.from_bytes(bytes.fromhex(digest), "big")
        item = (value, index, digest, dict(row))
        if len(heap) < count:
            heapq.heappush(heap, item)
        elif item > heap[0]:
            # The root holds the largest digest kept so far, so it is the one
            # that gives way when a row with a smaller digest arrives.
            heapq.heapreplace(heap, item)
    selected = sorted(((digest, row) for _value, _index, digest, row in heap), key=lambda e: e[0])
    return [row for _digest, row in selected]


def _largest_remainder(ideal: Mapping[str, float], count: int) -> dict[str, int]:
    """Split a row budget over the sources in proportion to their weights."""
    names = sorted(ideal)
    allocation = {name: int(math.floor(ideal[name])) for name in names}
    leftover = count - sum(allocation.values())
    if leftover > 0:
        order = sorted(names, key=lambda name: (-(ideal[name] - allocation[name]), name))
        for name in order[:leftover]:
            allocation[name] += 1
    return allocation


def allocate_rows(
    available: Mapping[str, int],
    weights: Mapping[str, float],
    total: int,
) -> dict[str, int]:
    """Distribute a row budget over the sources in proportion to their weights.

    A source that cannot fill its share hands the rows to the sources that still
    have rows left, so the mix keeps the requested size as far as the data
    allows and the report states what could not be filled.
    """
    names = sorted(available)
    if total <= 0:
        return {name: 0 for name in names}
    taken = {name: 0 for name in names}
    outstanding = total
    while outstanding > 0:
        eligible = [
            name for name in names if available[name] > taken[name] and weights.get(name, 0.0) > 0
        ]
        if not eligible:
            break
        weight_sum = sum(weights.get(name, 0.0) for name in eligible)
        ideal = {name: outstanding * weights.get(name, 0.0) / weight_sum for name in eligible}
        share = _largest_remainder(ideal, outstanding)
        added = 0
        for name in eligible:
            room = available[name] - taken[name]
            granted = min(share[name], room)
            taken[name] += granted
            added += granted
        if added == 0:
            for name in eligible:
                if taken[name] < available[name]:
                    taken[name] += 1
                    added += 1
                    break
        outstanding -= added
        if added == 0:
            break
    return taken


def requested_shares(
    available: Mapping[str, int],
    weights: Mapping[str, float],
    total: int,
) -> dict[str, int]:
    """Return the proportional share of the mix every source asked for."""
    names = sorted(available)
    if total <= 0:
        return {name: 0 for name in names}
    weight_sum = sum(weights.get(name, 0.0) for name in names)
    if weight_sum <= 0:
        return {name: 0 for name in names}
    ideal = {name: total * weights.get(name, 0.0) / weight_sum for name in names}
    return _largest_remainder(ideal, total)


def _normalize_source(
    spec: DatasetSpec,
    normalizer: Any,
    normalizer_name: str,
    output_directory: Path,
    *,
    dry_run: bool,
) -> tuple[SourceStats, list[dict[str, Any]]]:
    """Stream one dataset, normalize its rows and write the intermediate pairs file.

    The dry run writes no intermediate file, so it keeps the normalized rows in
    memory instead.
    """
    stats = SourceStats(spec=spec, normalizer=normalizer_name)
    path = output_directory / INTERMEDIATE_DIRECTORY / f"{spec.name}.jsonl"
    stats.intermediate_path = path
    files = _parquet_files(spec.location) if spec.kind == "parquet" else None
    if files is not None:
        stats.input_files = len(files)
    elif spec.kind == "hf":
        stats.input_files = 0
    else:
        stats.input_files = 1
    rows = _iter_rows(spec, files)
    pairs = (normalize_row(row, spec.name, normalizer=normalizer) for row in rows)
    if dry_run:
        kept: list[dict[str, Any]] = []
        for pair in pairs:
            stats.input_rows += 1
            if pair is None:
                stats.rejected_rows += 1
                continue
            stats.kept_rows += 1
            kept.append(pair)
        return stats, kept
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for pair in pairs:
            stats.input_rows += 1
            if pair is None:
                stats.rejected_rows += 1
                continue
            stats.kept_rows += 1
            handle.write(json.dumps(pair, ensure_ascii=False) + "\n")
    return stats, []


def _partition_counts(output_directory: Path) -> dict[str, dict[str, Any]]:
    """Count the rows and the per-source rows of every written partition."""
    partitions: dict[str, dict[str, Any]] = {}
    for partition in PARTITIONS:
        path = output_directory / f"{partition}.jsonl"
        rows = 0
        sources: Counter[str] = Counter()
        for row in read_jsonl(path):
            rows += 1
            sources[str(row.get("source", ""))] += 1
        partitions[partition] = {
            "path": path.name,
            "rows": rows,
            "sources": dict(sorted(sources.items())),
        }
    return partitions


def _predicted_partitions(
    rows: Sequence[Mapping[str, Any]],
    fractions: Sequence[float],
    seed: int,
) -> dict[str, dict[str, Any]]:
    """Predict the partition rows of a mix without writing a file."""
    train_ratio, dev_ratio, test_ratio = fractions
    plan = plan_split(
        rows,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )
    counts = {partition: 0 for partition in PARTITIONS}
    sources: dict[str, Counter[str]] = {partition: Counter() for partition in PARTITIONS}
    for row, partition in zip(rows, plan.assignment, strict=True):
        counts[partition] += 1
        sources[partition][str(row.get("source", ""))] += 1
    return {
        partition: {
            "path": f"{partition}.jsonl",
            "rows": counts[partition],
            "sources": dict(sorted(sources[partition].items())),
        }
        for partition in PARTITIONS
    }


def _identities(path: Path, kind: str) -> set[tuple[str, str]]:
    """Return the document or query identities of a written partition."""
    found: set[tuple[str, str]] = set()
    for row in read_jsonl(path):
        source = str(row.get("source", ""))
        if kind == "documents":
            found.add((source, str(row.get("source_id", ""))))
        else:
            found.add((source, str(row.get("query_id") or row.get("query", ""))))
    return found


def _assert_disjoint(output_directory: Path) -> dict[str, Any]:
    """Fail loudly when the written partitions share a document or a query."""
    overlaps: dict[str, dict[str, int]] = {"documents": {}, "queries": {}}
    names = list(PARTITIONS)
    for kind in ("documents", "queries"):
        identities = {
            partition: _identities(output_directory / f"{partition}.jsonl", kind)
            for partition in names
        }
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                count = len(identities[left] & identities[right])
                overlaps[kind][f"{left}|{right}"] = count
    leaked = {kind: pairs for kind, pairs in overlaps.items() if any(pairs.values())}
    if leaked:
        raise MixError(
            "refusing to emit a leaky split, the partitions overlap: "
            f"{json.dumps(leaked, sort_keys=True)}"
        )
    return {
        "zero_document_overlap": True,
        "zero_query_overlap": True,
        "overlap": overlaps,
    }


def build_mix(
    specs: Sequence[DatasetSpec],
    weights: Mapping[str, float],
    output_directory: Path,
    fractions: Sequence[float],
    seed: int,
    *,
    dry_run: bool = False,
    max_rows: int | None = None,
) -> dict[str, Any]:
    """Build the mix and return its report."""
    train_ratio, dev_ratio, test_ratio = fractions
    names = [spec.name for spec in specs]
    duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
    if duplicates:
        raise MixError(f"the dataset names are not unique: {', '.join(duplicates)}")
    if not dry_run:
        output_directory.mkdir(parents=True, exist_ok=True)
    stats: list[SourceStats] = []
    dry_rows_by_name: dict[str, list[dict[str, Any]]] = {}
    for spec in specs:
        normalizer_name = spec.normalizer or suggest_normalizer(spec.name, spec.location)
        if normalizer_name is None:
            raise MixError(
                f"no normalizer is known for dataset {spec.name!r} ({spec.location}); "
                f"pass --normalizer {spec.name}=<name> with one of: "
                f"{', '.join(sorted(NORMALIZERS))}"
            )
        normalizer = resolve_normalizer(normalizer_name)
        source_stats, kept_rows = _normalize_source(
            spec,
            normalizer,
            normalizer_name,
            output_directory,
            dry_run=dry_run,
        )
        stats.append(source_stats)
        dry_rows_by_name.setdefault(spec.name, []).extend(kept_rows)
    available = {entry.spec.name: entry.kept_rows for entry in stats}
    wanted = sum(available.values())
    total = min(wanted, max_rows) if max_rows else wanted
    targets = allocate_rows(available, weights, total)
    requested = requested_shares(available, weights, total)
    selected: list[dict[str, Any]] = []
    for entry in stats:
        entry.requested_rows = requested.get(entry.spec.name, 0)
        entry.target_rows = targets.get(entry.spec.name, 0)
        rows: Iterable[Mapping[str, Any]]
        if dry_run:
            # A normalized row keeps its own source label, which is not the mix
            # label, so the dry-run rows are keyed by the mix name instead of
            # being filtered on the row source.
            rows = dry_rows_by_name.get(entry.spec.name, [])
        elif entry.intermediate_path is not None:
            rows = read_jsonl(entry.intermediate_path)
        else:
            rows = []
        chosen = _select_rows(rows, entry.spec.name, entry.target_rows, seed)
        entry.selected_rows = len(chosen)
        entry.shortfall = max(entry.requested_rows - entry.selected_rows, 0)
        selected.extend(chosen)
    if not selected:
        raise MixError("the mix is empty, no row survived normalization and sampling")
    mix_path = output_directory / MIX_PAIRS_NAME
    if dry_run:
        partitions = _predicted_partitions(selected, fractions, seed)
        overlap: dict[str, Any] = {
            "zero_document_overlap": True,
            "zero_query_overlap": True,
            "overlap": {},
        }
    else:
        with mix_path.open("w", encoding="utf-8") as handle:
            for row in selected:
                handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        split_pairs(
            mix_path,
            output_directory,
            dev_ratio=dev_ratio,
            test_ratio=test_ratio,
            seed=seed,
        )
        overlap = _assert_disjoint(output_directory)
        partitions = _partition_counts(output_directory)
    for entry in stats:
        entry.final_counts = {
            partition: partitions[partition]["sources"].get(entry.spec.name, 0)
            for partition in PARTITIONS
        }
    weight_sum = sum(weights.values())
    selected_total = len(selected)
    report: dict[str, Any] = {
        "generated_by": "scripts/build_training_mix.py",
        "created_at": datetime.now(UTC).isoformat(),
        "dry_run": bool(dry_run),
        "seed": seed,
        "fractions": {"train": train_ratio, "dev": dev_ratio, "test": test_ratio},
        "proportions": {
            name: {
                "requested": weights.get(name, 0.0),
                "normalized": weights.get(name, 0.0) / weight_sum,
            }
            for name in sorted(weights)
        },
        "datasets": [entry.to_dict() for entry in stats],
        "totals": {
            "input_rows": sum(entry.input_rows for entry in stats),
            "kept_rows": sum(entry.kept_rows for entry in stats),
            "selected_rows": selected_total,
            "requested_rows": total,
            "shortfall": max(total - selected_total, 0),
        },
        "partitions": partitions,
        "overlap": overlap,
        "files": {
            "mix": str(mix_path),
            "intermediate": {
                entry.spec.name: str(entry.intermediate_path)
                for entry in stats
                if entry.intermediate_path is not None
            },
            "partitions": {
                partition: str(output_directory / f"{partition}.jsonl") for partition in PARTITIONS
            },
            "report": str(output_directory / MIX_REPORT_NAME),
        },
        "non_claims": [
            "No license review was performed, the mix is for local use only.",
            "The source name of a row is the operator's mix label, not a license judgement.",
            "The rows of a Hugging Face dataset are read with the datasets library, which "
            "is not a dependency of this repository.",
            "The rows of a parquet dataset are read with pyarrow, which is not a dependency "
            "of this repository.",
        ],
    }
    if not dry_run:
        (output_directory / MIX_REPORT_NAME).write_text(
            json.dumps(report, indent=2) + "\n", encoding="utf-8"
        )
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build the command line interface of the mix builder."""
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        action="append",
        required=True,
        metavar="NAME=SPEC",
        help=(
            "dataset spec, repeatable: name=path.jsonl, name=path.parquet, name=directory "
            "or name=hf:org/dataset[:split][:limit]"
        ),
    )
    parser.add_argument(
        "--proportion",
        action="append",
        default=[],
        metavar="NAME=WEIGHT",
        help="share of the mix of one dataset, repeatable",
    )
    parser.add_argument(
        "--normalizer",
        action="append",
        default=[],
        metavar="NAME=NORMALIZER",
        help="override the normalizer of one dataset, repeatable",
    )
    parser.add_argument(
        "--limit",
        action="append",
        default=[],
        metavar="NAME=COUNT",
        help="input row limit of one dataset, repeatable",
    )
    parser.add_argument(
        "--output-dir",
        required=True,
        type=Path,
        help="directory for the intermediate pairs, the mix, the partitions and the report",
    )
    parser.add_argument(
        "--fractions",
        nargs=3,
        type=float,
        default=[0.8, 0.1, 0.1],
        metavar=("TRAIN", "DEV", "TEST"),
        help="train, dev and test fractions, for example 0.8 0.1 0.1",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="sampling and split seed")
    parser.add_argument(
        "--max-rows",
        type=int,
        default=None,
        help="cap on the number of rows of the mix",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="report what would be built without writing a file",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the mix builder and write the report."""
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        specs = [_parse_spec(text) for text in args.dataset]
        names = [spec.name for spec in specs]
        duplicates = sorted(name for name, count in Counter(names).items() if count > 1)
        if duplicates:
            raise MixError(f"the dataset names are not unique: {', '.join(duplicates)}")
        weights = _parse_proportions(args.proportion, names)
        overrides = _parse_overrides(args.normalizer, names)
        limits = _parse_limits(args.limit, names)
        fractions = _parse_fractions(args.fractions)
        if args.max_rows is not None and args.max_rows < 1:
            raise MixError("--max-rows must be at least one")
        specs = [
            replace(
                spec,
                normalizer=overrides.get(spec.name),
                limit=limits.get(spec.name, spec.limit),
            )
            for spec in specs
        ]
        report = build_mix(
            specs,
            weights,
            args.output_dir,
            fractions,
            args.seed,
            dry_run=bool(args.dry_run),
            max_rows=args.max_rows,
        )
    except (MixError, UnknownNormalizerError, ValueError, OSError) as exc:
        print(f"build_training_mix failed: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

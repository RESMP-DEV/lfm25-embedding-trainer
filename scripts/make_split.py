#!/usr/bin/env python3
"""Create a group-safe, document-disjoint train/dev/test split with a verifiable manifest.

The script reads one common pairs file, writes ``train.jsonl``, ``dev.jsonl`` and
``test.jsonl``, and writes a manifest that records the split rule, the seed, the
per-partition row, unique query and unique document counts, the sha256 of every
partition file, and the result of an explicit zero-document-overlap assertion.
The script fails loudly instead of emitting a leaky split.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

try:
    from lfm25_embedding_trainer.data import _query_identifier, _stable_id, read_jsonl
    from lfm25_embedding_trainer.splitting import (
        DEFAULT_SEED,
        PARTITIONS,
        SPLIT_RULE_VERSION,
        plan_split,
        write_partitions,
    )
except ModuleNotFoundError:  # pragma: no cover - source checkout without an install
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from lfm25_embedding_trainer.data import _query_identifier, _stable_id, read_jsonl
    from lfm25_embedding_trainer.splitting import (
        DEFAULT_SEED,
        PARTITIONS,
        SPLIT_RULE_VERSION,
        plan_split,
        write_partitions,
    )


class SplitError(RuntimeError):
    """Raised when the split cannot be certified as document-disjoint."""


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _identities(rows: Iterable[Mapping[str, Any]]) -> dict[str, set[tuple[str, str]]]:
    queries: set[tuple[str, str]] = set()
    documents: set[tuple[str, str]] = set()
    groups: set[tuple[str, str]] = set()
    for line_number, row in enumerate(rows, 1):
        source = _stable_id(row.get("source"), label=f"pair row {line_number} source")
        document_id = _stable_id(row.get("source_id"), label=f"pair row {line_number} source ID")
        raw_group_id = (
            row["group_id"]
            if "group_id" in row and row["group_id"] is not None
            else row.get("source_id")
        )
        group_id = _stable_id(raw_group_id, label=f"pair row {line_number} group ID")
        queries.add((source, _query_identifier(row)))
        documents.add((source, document_id))
        groups.add((source, group_id))
    return {"queries": queries, "documents": documents, "groups": groups}


def _overlap(left: set[tuple[str, str]], right: set[tuple[str, str]]) -> int:
    return len(left & right)


def _pairwise_overlaps(per_partition: Mapping[str, Mapping[str, set[tuple[str, str]]]]) -> dict:
    overlaps: dict[str, dict[str, int]] = {}
    for kind in ("documents", "queries", "groups"):
        counts: dict[str, int] = {}
        names = list(per_partition)
        for index, left in enumerate(names):
            for right in names[index + 1 :]:
                counts[f"{left}|{right}"] = _overlap(
                    per_partition[left][kind], per_partition[right][kind]
                )
        overlaps[kind] = counts
    return overlaps


def _read_partition(path: Path) -> list[dict[str, Any]]:
    return list(read_jsonl(path))


def _write_manifest(path: Path, manifest: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(manifest, indent=2, sort_keys=False) + "\n", encoding="utf-8")


def build_split(
    input_path: Path,
    output_directory: Path,
    fractions: Sequence[float],
    seed: int,
) -> dict[str, Any]:
    """Write the partitions and return the manifest that certifies them."""
    train_ratio, dev_ratio, test_ratio = fractions
    rows = list(read_jsonl(input_path))
    if not rows:
        raise SplitError(f"input pairs file {input_path} is empty")
    plan = plan_split(
        rows,
        train_ratio=train_ratio,
        dev_ratio=dev_ratio,
        test_ratio=test_ratio,
        seed=seed,
    )

    planned_rows: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row, partition in zip(rows, plan.assignment, strict=True):
        planned_rows[partition].append(row)
    planned_identities = {
        partition: _identities(partition_rows) for partition, partition_rows in planned_rows.items()
    }
    planned_overlaps = _pairwise_overlaps(planned_identities)
    leaked = {
        kind: pair
        for kind, pairs in planned_overlaps.items()
        for pair, count in pairs.items()
        if count
    }
    if leaked:
        raise SplitError(
            "refusing to emit a leaky split, the planned partitions overlap: "
            f"{json.dumps(leaked, sort_keys=True)}"
        )

    output_directory.mkdir(parents=True, exist_ok=True)
    counts = write_partitions(rows, plan, output_directory)

    partitions: dict[str, Any] = {}
    written_identities: dict[str, Mapping[str, set[tuple[str, str]]]] = {}
    for partition in PARTITIONS:
        path = output_directory / f"{partition}.jsonl"
        partition_rows = _read_partition(path)
        identities = _identities(partition_rows)
        written_identities[partition] = identities
        partitions[partition] = {
            "path": path.name,
            "rows": len(partition_rows),
            "unique_queries": len(identities["queries"]),
            "unique_documents": len(identities["documents"]),
            "unique_groups": len(identities["groups"]),
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
        }
        if partitions[partition]["rows"] != counts[partition]:
            raise SplitError(
                f"partition {partition} holds {partitions[partition]['rows']} rows "
                f"but {counts[partition]} were planned"
            )

    written_overlaps = _pairwise_overlaps(written_identities)
    document_overlap = written_overlaps["documents"]
    zero_document_overlap = all(count == 0 for count in document_overlap.values())
    if not zero_document_overlap:
        for name in ("train.jsonl", "dev.jsonl", "test.jsonl"):
            candidate = output_directory / name
            if candidate.exists():
                candidate.unlink()
        raise SplitError(
            "refusing to emit a leaky split, the written partitions share documents: "
            f"{json.dumps(document_overlap, sort_keys=True)}"
        )

    manifest: dict[str, Any] = {
        "generated_by": "scripts/make_split.py",
        "split_rule": {
            "version": SPLIT_RULE_VERSION,
            "algorithm": (
                "blake2b-bucketed union-find over query, document-group and document identity nodes"
            ),
            "identity": {
                "query": "(source, query_id or query text)",
                "document_group": "(source, group_id, defaulting to source_id)",
                "document": "(source, source_id)",
            },
            "guarantees": [
                "a query identity appears in exactly one partition",
                "a document group identity appears in exactly one partition",
                "a document identity appears in exactly one partition",
            ],
            "bucket": (
                "value = (int.from_bytes(blake2b(json(sorted(component_nodes)))[:8], 'big') "
                "+ seed * 0x9E3779B97F4A7C15) % 2**64; bucket = value / 2**64"
            ),
            "assignment": (
                "bucket < test_ratio selects test, bucket < test_ratio + dev_ratio selects "
                "dev, otherwise train"
            ),
        },
        "seed": seed,
        "fractions": {
            "train": train_ratio,
            "dev": dev_ratio,
            "test": test_ratio,
        },
        "input": {
            "path": str(input_path),
            "rows": len(rows),
            "sha256": _sha256_file(input_path),
        },
        "totals": {
            "rows": len(rows),
            "unique_queries": plan.queries,
            "unique_documents": plan.documents,
            "unique_groups": plan.groups,
            "components": plan.components,
        },
        "partitions": partitions,
        "overlap": {
            "assertion": (
                "no document identity appears in more than one partition, and the same "
                "holds for query and document-group identities"
            ),
            "passed": zero_document_overlap
            and all(count == 0 for count in written_overlaps["queries"].values())
            and all(count == 0 for count in written_overlaps["groups"].values()),
            "zero_document_overlap": zero_document_overlap,
            "document_overlap": document_overlap,
            "query_overlap": written_overlaps["queries"],
            "group_overlap": written_overlaps["groups"],
        },
        "conflicts": {
            "documents_spanning_multiple_groups": len(plan.conflicts),
            "forced_group_merges": sum(1 for conflict in plan.conflicts if conflict.forced_merge),
            "documents_sharing_text": plan.shared_text_documents,
            "examples": [conflict.to_dict() for conflict in plan.conflicts[:20]],
        },
    }
    return manifest


def _parse_fractions(values: Sequence[str]) -> tuple[float, float, float]:
    if len(values) != 3:
        raise argparse.ArgumentTypeError("expected three fractions for train, dev and test")
    parsed = []
    for value in values:
        try:
            fraction = float(value)
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"{value!r} is not a number") from exc
        if fraction < 0:
            raise argparse.ArgumentTypeError(f"{value!r} is negative")
        parsed.append(fraction)
    total = sum(parsed)
    if abs(total - 1.0) > 1e-9:
        raise argparse.ArgumentTypeError(f"fractions must sum to 1.0, got {total!r}")
    return parsed[0], parsed[1], parsed[2]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", required=True, type=Path, help="common pairs JSONL file")
    parser.add_argument(
        "--output-dir", required=True, type=Path, help="directory for the three partitions"
    )
    parser.add_argument(
        "--fractions",
        nargs=3,
        default=["0.8", "0.1", "0.1"],
        metavar=("TRAIN", "DEV", "TEST"),
        help="train, dev and test fractions, for example 0.8 0.1 0.1",
    )
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED, help="bucketing seed")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=None,
        help="manifest path, defaults to <output-dir>/manifest.json",
    )
    args = parser.parse_args(argv)

    fractions = _parse_fractions(args.fractions)
    manifest_path = args.manifest or (args.output_dir / "manifest.json")
    try:
        manifest = build_split(args.input, args.output_dir, fractions, args.seed)
    except (SplitError, ValueError) as exc:
        print(f"make_split failed: {exc}", file=sys.stderr)
        return 2
    _write_manifest(manifest_path, manifest)
    for partition in PARTITIONS:
        summary = manifest["partitions"][partition]
        print(
            f"{partition}: {summary['rows']} rows, "
            f"{summary['unique_queries']} queries, "
            f"{summary['unique_documents']} documents, sha256 {summary['sha256']}"
        )
    print(f"zero document overlap: {manifest['overlap']['zero_document_overlap']}")
    print(f"manifest: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

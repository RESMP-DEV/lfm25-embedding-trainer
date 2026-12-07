"""Dataset preparation and validation for the trainer's pair schema.

A training pair is a JSON object with the required fields ``query``, ``positive``,
``source`` and ``source_id``. The optional ``group_id`` keeps sibling documents inside
one split, the optional ``query_id`` names the query behind a row, and the optional
``negatives`` list carries mined hard negatives.

Every negative is a document reference with the same shape as the positive document:
``source`` names the corpus namespace, ``source_id`` identifies the document inside that
namespace, and ``text`` holds the document body. Files written before hard-negative
mining stay valid, because a row without ``negatives`` validates and trains exactly as
before, and the contrastive loss keeps using the in-batch columns as its negatives.
"""

from __future__ import annotations

import json
import os
import tempfile
from collections import Counter
from collections.abc import Iterator
from pathlib import Path
from typing import Any, cast

REQUIRED_PAIR_FIELDS = ("query", "positive", "source", "source_id")
OPTIONAL_PAIR_FIELDS = ("query_id", "group_id", "negatives")
NEGATIVE_REFERENCE_FIELDS = ("source", "source_id", "text")


def _stable_id(value: object, *, label: str) -> str:
    """Normalize a stable identifier without turning null or empty IDs into data."""
    if value is None:
        raise ValueError(f"{label} is missing or null")
    normalized = str(value)
    if not normalized.strip():
        raise ValueError(f"{label} is empty")
    return normalized


def _normalized_text(text: str) -> str:
    """Collapse whitespace and case so equal documents compare equal."""
    return " ".join(text.split()).casefold()


def make_document_reference(source: object, source_id: object, text: object) -> dict[str, str]:
    """Build a document reference in the shape shared by positives and mined negatives."""
    if not isinstance(text, str) or not text.strip():
        raise ValueError("document reference text is empty")
    return {
        "source": _stable_id(source, label="document reference source"),
        "source_id": _stable_id(source_id, label="document reference source_id"),
        "text": text,
    }


def validate_negatives(row: dict[str, Any], *, line_number: int) -> list[dict[str, str]]:
    """Validate the optional negatives of a pair row and return the normalized references.

    A row without a negatives field returns an empty list, so datasets written before
    hard-negative mining keep validating. A negative may not repeat the row's own
    positive document, neither by identity nor by text, because that would put a
    positive into the denominator of the contrastive objective.
    """
    if "negatives" not in row or row["negatives"] is None:
        return []
    raw_negatives = row["negatives"]
    if not isinstance(raw_negatives, list):
        raise ValueError(f"pair row {line_number} field 'negatives' must be a list")
    positive_identity: tuple[str, str] | None = None
    if "source" in row and "source_id" in row:
        positive_identity = (str(row["source"]), str(row["source_id"]))
    positive_text = row.get("positive")
    seen: set[tuple[str, str]] = set()
    references: list[dict[str, str]] = []
    for index, raw_negative in enumerate(raw_negatives, 1):
        if not isinstance(raw_negative, dict):
            raise ValueError(f"pair row {line_number} negative {index} must be an object")
        negative = cast("dict[str, Any]", raw_negative)
        missing = [field for field in NEGATIVE_REFERENCE_FIELDS if field not in negative]
        if missing:
            raise ValueError(
                f"pair row {line_number} negative {index} is missing fields: {', '.join(missing)}"
            )
        try:
            reference = make_document_reference(
                negative["source"],
                negative["source_id"],
                negative["text"],
            )
        except ValueError as exc:
            raise ValueError(f"pair row {line_number} negative {index}: {exc}") from exc
        identity = (reference["source"], reference["source_id"])
        if identity == positive_identity:
            raise ValueError(
                f"pair row {line_number} negative {index} repeats the positive document"
            )
        if identity in seen:
            raise ValueError(f"pair row {line_number} negative {index} repeats an earlier negative")
        if isinstance(positive_text, str) and _normalized_text(
            reference["text"]
        ) == _normalized_text(positive_text):
            raise ValueError(
                f"pair row {line_number} negative {index} repeats the positive document text"
            )
        seen.add(identity)
        references.append(reference)
    return references


def _query_identifier(row: dict[str, Any]) -> str:
    if "query_id" in row and row["query_id"] is not None:
        return _stable_id(row["query_id"], label="query_id")
    return _stable_id(row["query"], label="query")


def _umask_adjusted_file_mode() -> int:
    """Return a 0644-class file mode that honors the process umask."""
    mask = os.umask(0)
    os.umask(mask)
    return 0o666 & ~mask


def _write_jsonl_atomically(rows: list[dict[str, Any]], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    descriptor, partial_name = tempfile.mkstemp(
        dir=output_path.parent,
        prefix=f".{output_path.name}.",
        suffix=".partial",
    )
    partial_path = Path(partial_name)
    try:
        with os.fdopen(descriptor, "w", encoding="utf-8") as output:
            for row in rows:
                output.write(json.dumps(row, ensure_ascii=False) + "\n")
            output.flush()
            os.fsync(output.fileno())
        partial_path.chmod(_umask_adjusted_file_mode())
        partial_path.replace(output_path)
    except BaseException:
        partial_path.unlink(missing_ok=True)
        raise


def _reject_output_alias(output_path: Path, *input_paths: Path) -> None:
    output = output_path.resolve(strict=False)
    if any(output == path.resolve(strict=False) for path in input_paths):
        raise ValueError("output path must not alias an input path")


def read_jsonl(path: Path) -> Iterator[dict[str, Any]]:
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"line {line_number} must contain a JSON object")
            yield row


def prepare_pairs(
    input_path: Path,
    output_path: Path,
    *,
    query_field: str = "query",
    positive_field: str = "positive",
    id_field: str = "id",
    source: str = "default",
    source_field: str | None = None,
    group_field: str | None = None,
) -> int:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with output_path.open("w", encoding="utf-8") as output:
        for line_number, row in enumerate(read_jsonl(input_path), 1):
            try:
                query = row[query_field]
                positive = row[positive_field]
                source_id = row[id_field]
                source_name = row[source_field] if source_field else source
            except KeyError as exc:
                raise ValueError(
                    f"input row {line_number} is missing field {exc.args[0]!r}"
                ) from exc
            if not isinstance(query, str) or not query.strip():
                raise ValueError(f"input row {line_number} has an empty query")
            if not isinstance(positive, str) or not positive.strip():
                raise ValueError(f"input row {line_number} has an empty positive document")
            pair = {
                "query": query,
                "positive": positive,
                "source": str(source_name),
                "source_id": str(source_id),
            }
            if group_field is not None:
                if group_field not in row:
                    raise ValueError(f"input row {line_number} is missing field {group_field!r}")
                pair["group_id"] = str(row[group_field])
            output.write(json.dumps(pair, ensure_ascii=False) + "\n")
            count += 1
    if count == 0:
        raise ValueError("input dataset is empty")
    return count


def link_retrieval_pairs(
    queries_path: Path,
    documents_path: Path,
    output_path: Path,
    *,
    query_field: str = "query",
    positive_ids_field: str = "positive_ids",
    document_id_field: str = "id",
    text_field: str = "text",
    group_field: str | None = "group_id",
    source: str = "default",
) -> int:
    """Join query relevance labels to a separate document corpus by stable ID."""
    _reject_output_alias(output_path, queries_path, documents_path)
    documents: dict[str, tuple[str, str]] = {}
    for line_number, row in enumerate(read_jsonl(documents_path), 1):
        try:
            raw_document_id = row[document_id_field]
            text = row[text_field]
        except KeyError as exc:
            raise ValueError(
                f"document row {line_number} is missing field {exc.args[0]!r}"
            ) from exc
        document_id = _stable_id(raw_document_id, label=f"document row {line_number} ID")
        if document_id in documents:
            raise ValueError(f"duplicate document ID {document_id!r}")
        if not isinstance(text, str) or not text.strip():
            raise ValueError(f"document row {line_number} has empty text")
        group_id = document_id
        if group_field is not None and row.get(group_field) is not None:
            group_id = _stable_id(row[group_field], label=f"document row {line_number} group ID")
        documents[document_id] = (text, group_id)
    if not documents:
        raise ValueError("document corpus is empty")

    pairs: list[dict[str, Any]] = []
    query_text_by_id: dict[str, str] = {}
    seen_pairs: set[tuple[str, str]] = set()
    for line_number, row in enumerate(read_jsonl(queries_path), 1):
        try:
            query = row[query_field]
            positive_ids = row[positive_ids_field]
        except KeyError as exc:
            raise ValueError(f"query row {line_number} is missing field {exc.args[0]!r}") from exc
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"query row {line_number} has an empty query")
        query_id = (
            _stable_id(row["id"], label=f"query row {line_number} ID")
            if "id" in row and row["id"] is not None
            else query
        )
        previous_query = query_text_by_id.setdefault(query_id, query)
        if previous_query != query:
            raise ValueError(
                f"query row {line_number} reuses ID {query_id!r} with different query text"
            )
        if not isinstance(positive_ids, list) or not positive_ids:
            raise ValueError(
                f"query row {line_number} field {positive_ids_field!r} must be a non-empty list"
            )
        seen_ids: set[str] = set()
        for raw_document_id in positive_ids:
            document_id = _stable_id(
                raw_document_id,
                label=f"query row {line_number} positive document ID",
            )
            if document_id in seen_ids:
                continue
            seen_ids.add(document_id)
            if document_id not in documents:
                raise ValueError(
                    f"query row {line_number} references unknown document ID {document_id!r}"
                )
            pair_key = (query_id, document_id)
            if pair_key in seen_pairs:
                continue
            seen_pairs.add(pair_key)
            positive, group_id = documents[document_id]
            pairs.append(
                {
                    "query": query,
                    "query_id": query_id,
                    "positive": positive,
                    "source": source,
                    "source_id": document_id,
                    "group_id": group_id,
                }
            )
    if not pairs:
        raise ValueError("query dataset is empty")
    _write_jsonl_atomically(pairs, output_path)
    return len(pairs)


def validate_pairs(path: Path) -> dict[str, Any]:
    sources: Counter[str] = Counter()
    document_keys: set[tuple[str, str]] = set()
    groups: set[tuple[str, str]] = set()
    rows = 0
    for line_number, row in enumerate(read_jsonl(path), 1):
        missing = [field for field in REQUIRED_PAIR_FIELDS if field not in row]
        if missing:
            raise ValueError(f"pair row {line_number} is missing fields: {', '.join(missing)}")
        for field in ("query", "positive"):
            if not isinstance(row[field], str) or not row[field].strip():
                raise ValueError(f"pair row {line_number} has an empty {field}")
        source = str(row["source"])
        source_id = str(row["source_id"])
        validate_negatives(row, line_number=line_number)
        group_id = str(row.get("group_id") or source_id)
        sources[source] += 1
        document_keys.add((source, source_id))
        groups.add((source, group_id))
        rows += 1
    if rows == 0:
        raise ValueError("pair dataset is empty")
    return {
        "pairs": rows,
        "unique_documents": len(document_keys),
        "unique_groups": len(groups),
        "sources": dict(sorted(sources.items())),
    }

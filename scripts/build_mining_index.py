#!/usr/bin/env python3
"""Build a Milvus index of unique mix-v2 positives for hard-negative mining.

The indexer streams JSONL rows, keeps the first positive for each
``(source, source_id)`` identity, embeds positives with the local
OpenAI-compatible endpoint, and inserts the same four fields searched by
``scripts/mine_negatives.py``: ``id``, ``content``, ``metadata``, and ``vector``.

The Milvus collection uses the live local indexer's quick-setup schema and
COSINE metric. The primary key is a SHA-256 digest of ``(source, source_id)``, so keys from
different source namespaces cannot collide. Metadata retains the original
``source_id`` used by dataset identity checks and text-based positive exclusion.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_INPUT = Path("build/mix-v2/mix.jsonl")
DEFAULT_EMBEDDING_URL = "http://127.0.0.1:1236/v1"
DEFAULT_EMBEDDING_MODEL = "jina-code-embeddings-1.5b-block-gptq-mxfp4-32k"
DEFAULT_EMBEDDING_DIMENSION = 1536
DEFAULT_MILVUS_URL = "http://127.0.0.1:19530"
DEFAULT_EMBED_BATCH = 64
DEFAULT_INSERT_BATCH = 500
FIRST_DRY_RUN_ROWS = 3
PROGRESS_EVERY_BATCHES = 10

MILVUS_HAS_PATH = "/v2/vectordb/collections/has"
MILVUS_CREATE_PATH = "/v2/vectordb/collections/create"
MILVUS_DROP_PATH = "/v2/vectordb/collections/drop"
MILVUS_INSERT_PATH = "/v2/vectordb/entities/insert"


def _load_milvus_post_json() -> Any:
    """Import the miner's HTTP helper without adding a package dependency."""
    script_path = Path(__file__).resolve()
    source_root = script_path.parent.parent / "src"
    inserted = False
    if source_root.is_dir() and str(source_root) not in sys.path:
        sys.path.insert(0, str(source_root))
        inserted = True
    try:
        spec = importlib.util.spec_from_file_location(
            "mine_negatives_builder_dependency",
            script_path.with_name("mine_negatives.py"),
        )
        helper_path = script_path.with_name("mine_negatives.py")
        if spec is None or spec.loader is None:
            raise RuntimeError(f"cannot import the Milvus HTTP helper from {helper_path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        return module._post_json
    finally:
        if inserted:
            sys.path.remove(str(source_root))


_post_json = _load_milvus_post_json()


@dataclass(frozen=True, slots=True)
class IndexDocument:
    """One unique positive ready for embedding."""

    source: str
    source_id: str
    content: str


@dataclass(slots=True)
class InputCounts:
    """Streaming input statistics."""

    rows: int = 0
    documents: int = 0
    duplicates: int = 0
    first_rows: list[IndexDocument] | None = None


def stable_entity_id(source: str, source_id: str) -> str:
    """Build the stable primary key for a source-qualified positive identity."""
    return hashlib.sha256(f"{source}\0{source_id}".encode()).hexdigest()


def _parse_dimension(value: str) -> int:
    try:
        dimension = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError("embedding dimension must be an integer") from exc
    if dimension <= 0:
        raise argparse.ArgumentTypeError("embedding dimension must be positive")
    return dimension


def _check_success(payload: dict[str, Any], *, operation: str, url: str) -> None:
    code = payload.get("code")
    if code != 0:
        message = payload.get("message", "unknown error")
        raise RuntimeError(f"Milvus {operation} failed at {url} with code {code}: {message}")


def read_jsonl(path: Path) -> Iterator[tuple[int, dict[str, Any]]]:
    """Read one JSON object per line, retaining its source line number."""
    with path.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"{path}: invalid JSON on line {line_number}: {exc.msg}") from exc
            if not isinstance(row, dict):
                raise ValueError(f"{path}: line {line_number} must contain a JSON object")
            yield line_number, row


def _document_from_row(
    row: dict[str, Any],
    *,
    path: Path,
    line_number: int,
) -> IndexDocument:
    missing = [field for field in ("source", "source_id", "positive") if field not in row]
    if missing:
        joined = ", ".join(missing)
        raise ValueError(f"{path}: line {line_number} is missing fields: {joined}")
    source_value = row["source"]
    source_id_value = row["source_id"]
    content = row["positive"]
    if not isinstance(source_value, str) or not source_value.strip():
        raise ValueError(f"{path}: line {line_number} has an empty source")
    if not isinstance(source_id_value, str) or not source_id_value.strip():
        raise ValueError(f"{path}: line {line_number} has an empty source_id")
    if not isinstance(content, str) or not content.strip():
        raise ValueError(f"{path}: line {line_number} has an empty positive document")
    return IndexDocument(source=source_value, source_id=source_id_value, content=content)


def iter_unique_documents(
    paths: Sequence[Path],
    *,
    limit: int | None = None,
) -> Iterator[IndexDocument]:
    """Stream unique positives, keeping the first text for every identity."""
    seen: set[tuple[str, str]] = set()
    emitted = 0
    for path in paths:
        for line_number, row in read_jsonl(path):
            document = _document_from_row(row, path=path, line_number=line_number)
            identity = (document.source, document.source_id)
            if identity in seen:
                continue
            seen.add(identity)
            yield document
            emitted += 1
            if limit is not None and emitted >= limit:
                return


def count_unique_documents(
    paths: Sequence[Path],
    *,
    limit: int | None = None,
    first_rows: int = 0,
) -> InputCounts:
    """Count rows and unique identities without loading positive text beyond samples."""
    counts = InputCounts(first_rows=[] if first_rows else None)
    seen: set[tuple[str, str]] = set()
    stop = False
    for path in paths:
        for line_number, row in read_jsonl(path):
            counts.rows += 1
            document = _document_from_row(row, path=path, line_number=line_number)
            identity = (document.source, document.source_id)
            if identity in seen:
                counts.duplicates += 1
                continue
            seen.add(identity)
            counts.documents += 1
            if counts.first_rows is not None and len(counts.first_rows) < first_rows:
                counts.first_rows.append(document)
            if limit is not None and counts.documents >= limit:
                stop = True
                break
        if stop:
            break
    return counts


def parse_embeddings(
    payload: dict[str, Any], texts: Sequence[str], *, dimension: int
) -> list[list[float]]:
    """Validate and decode an OpenAI-compatible embedding response."""
    data = payload.get("data")
    if not isinstance(data, list) or len(data) != len(texts):
        found = len(data) if isinstance(data, list) else 0
        raise RuntimeError(f"embedding endpoint returned {found} vectors for {len(texts)} inputs")
    vectors: list[list[float]] = []
    for entry in data:
        if not isinstance(entry, dict):
            raise RuntimeError("embedding endpoint returned a malformed vector entry")
        raw_vector = entry.get("embedding")
        if not isinstance(raw_vector, list) or not raw_vector:
            raise RuntimeError("embedding endpoint returned an empty vector")
        if len(raw_vector) != dimension:
            raise RuntimeError(
                f"embedding endpoint returned {len(raw_vector)} dimensions, expected {dimension}"
            )
        vectors.append([float(value) for value in raw_vector])
    return vectors


class HttpEmbeddingClient:
    """OpenAI-compatible positive-text embedding client."""

    def __init__(
        self,
        url: str,
        model: str,
        dimension: int,
        *,
        timeout: float = 120.0,
    ) -> None:
        self._url = url.rstrip("/")
        self._model = model
        self._dimension = dimension
        self._timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed a non-empty text batch and validate its response shape."""
        if not texts:
            return []
        payload = _post_json(
            f"{self._url}/embeddings",
            {"model": self._model, "input": list(texts)},
            timeout=self._timeout,
        )
        return parse_embeddings(payload, texts, dimension=self._dimension)


class MilvusRestClient:
    """Milvus REST v2 client for the collection lifecycle and batch inserts."""

    def __init__(
        self,
        url: str,
        dimension: int,
        *,
        token: str | None = None,
        timeout: float = 120.0,
    ) -> None:
        self._url = url.rstrip("/")
        self._dimension = dimension
        self._token = token or None
        self._timeout = timeout

    def _post(self, path: str, payload: dict[str, Any], *, operation: str) -> dict[str, Any]:
        url = f"{self._url}{path}"
        response = _post_json(url, payload, timeout=self._timeout, api_key=self._token)
        _check_success(response, operation=operation, url=url)
        return response

    def has_collection(self, collection: str) -> bool:
        payload = self._post(
            MILVUS_HAS_PATH,
            {"dbName": "default", "collectionName": collection},
            operation="has_collection",
        )
        data = payload.get("data")
        if not isinstance(data, dict) or not isinstance(data.get("has"), bool):
            raise RuntimeError(f"Milvus returned a malformed has_collection response: {payload!r}")
        return data["has"]

    def create_collection(self, collection: str) -> None:
        """Create the same quick-setup COSINE collection searched by the miner."""
        self._post(
            MILVUS_CREATE_PATH,
            {
                "dbName": "default",
                "collectionName": collection,
                "dimension": self._dimension,
                "metricType": "COSINE",
                "primaryFieldName": "id",
                "vectorFieldName": "vector",
            },
            operation="create_collection",
        )

    def drop_collection(self, collection: str) -> None:
        self._post(
            MILVUS_DROP_PATH,
            {"dbName": "default", "collectionName": collection},
            operation="drop_collection",
        )

    def prepare(self, collection: str, *, recreate: bool) -> bool:
        """Drop when requested; otherwise refuse to overwrite an existing collection."""
        exists = self.has_collection(collection)
        if recreate:
            if exists:
                self.drop_collection(collection)
            self.create_collection(collection)
            return recreate
        if exists:
            raise RuntimeError(
                f"collection {collection!r} already exists; pass --recreate to replace it"
            )
        self.create_collection(collection)
        return False

    @staticmethod
    def entity(document: IndexDocument, vector: Sequence[float]) -> dict[str, Any]:
        return {
            "id": stable_entity_id(document.source, document.source_id),
            "content": document.content,
            "metadata": {"source": document.source, "source_id": document.source_id},
            "vector": list(vector),
        }

    def insert(self, collection: str, entities: Sequence[dict[str, Any]]) -> int:
        if not entities:
            return 0
        payload = self._post(
            MILVUS_INSERT_PATH,
            {"dbName": "default", "collectionName": collection, "data": list(entities)},
            operation="insert",
        )
        data = payload.get("data")
        if not isinstance(data, dict):
            raise RuntimeError(f"Milvus returned a malformed insert response: {payload!r}")
        inserted = data.get("insertCount")
        if not isinstance(inserted, int) or inserted != len(entities):
            raise RuntimeError(f"Milvus inserted {inserted!r} entities, expected {len(entities)}")
        return inserted


def _progress(batch_count: int, message: str) -> None:
    sys.stderr.write(f"progress batch={batch_count} {message}\n")
    sys.stderr.flush()


def build_index(
    paths: Sequence[Path],
    *,
    collection: str,
    embedder: Any,
    milvus: MilvusRestClient,
    embed_batch: int,
    insert_batch: int,
    dimension: int,
    recreate: bool,
    limit: int | None = None,
) -> dict[str, Any]:
    """Stream, dedupe, embed, and insert the positive corpus."""
    if embed_batch <= 0:
        raise ValueError("embed batch must be positive")
    if insert_batch <= 0:
        raise ValueError("insert batch must be positive")
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive")

    recreated = milvus.prepare(collection, recreate=recreate)
    seen: set[tuple[str, str]] = set()
    text_batch: list[str] = []
    document_batch: list[IndexDocument] = []
    entity_batch: list[dict[str, Any]] = []
    counts = InputCounts()
    embed_requests = 0
    insert_requests = 0
    inserted = 0
    batch_count = 0

    def embed_current_batch() -> None:
        nonlocal embed_requests, batch_count
        if not text_batch:
            return
        vectors = embedder.embed(text_batch)
        embed_requests += 1
        batch_count += 1
        for document, vector in zip(document_batch, vectors, strict=True):
            entity_batch.append(milvus.entity(document, vector))
        if batch_count % PROGRESS_EVERY_BATCHES == 0:
            _progress(
                batch_count,
                f"embedded={counts.documents} embed_requests={embed_requests} inserted={inserted}",
            )
        text_batch.clear()
        document_batch.clear()

    def insert_full_batches() -> None:
        nonlocal insert_requests, inserted, batch_count
        while len(entity_batch) >= insert_batch:
            chunk = entity_batch[:insert_batch]
            inserted += milvus.insert(collection, chunk)
            insert_requests += 1
            batch_count += 1
            del entity_batch[:insert_batch]
            if batch_count % PROGRESS_EVERY_BATCHES == 0:
                _progress(
                    batch_count,
                    f"embedded={counts.documents} embed_requests={embed_requests} "
                    f"inserted={inserted}",
                )

    for path in paths:
        for line_number, row in read_jsonl(path):
            counts.rows += 1
            document = _document_from_row(row, path=path, line_number=line_number)
            identity = (document.source, document.source_id)
            if identity in seen:
                counts.duplicates += 1
                continue
            seen.add(identity)
            counts.documents += 1
            text_batch.append(document.content)
            document_batch.append(document)
            if len(text_batch) == embed_batch:
                embed_current_batch()
                insert_full_batches()
            if limit is not None and counts.documents >= limit:
                break
        if limit is not None and counts.documents >= limit:
            break

    embed_current_batch()
    while entity_batch:
        chunk = entity_batch[:insert_batch]
        inserted += milvus.insert(collection, chunk)
        insert_requests += 1
        batch_count += 1
        del entity_batch[:insert_batch]
    _progress(
        batch_count,
        f"embedded={counts.documents} embed_requests={embed_requests} "
        f"inserted={inserted} done=true",
    )
    return {
        "collection": collection,
        "rows": counts.rows,
        "unique_documents": counts.documents,
        "duplicates": counts.duplicates,
        "embedded": counts.documents,
        "inserted": inserted,
        "embed_requests": embed_requests,
        "insert_requests": insert_requests,
        "recreated": recreated,
    }


def build_parser() -> argparse.ArgumentParser:
    """Build the mining-index command line interface."""
    parser = argparse.ArgumentParser(
        description="Build a Milvus collection of unique positives for mine_negatives.py.",
    )
    parser.add_argument(
        "--input",
        action="append",
        type=Path,
        default=[],
        help="positive JSONL file; repeat to merge (default build/mix-v2/mix.jsonl)",
    )
    parser.add_argument("--collection", required=True, help="Milvus collection to create")
    parser.add_argument(
        "--embedding-url",
        default=os.environ.get("EMBEDDING_URL") or DEFAULT_EMBEDDING_URL,
        help="OpenAI-compatible embeddings base URL",
    )
    parser.add_argument(
        "--embedding-model",
        default=os.environ.get("EMBEDDING_MODEL") or DEFAULT_EMBEDDING_MODEL,
        help="embedding model name",
    )
    parser.add_argument(
        "--embedding-dimension",
        type=_parse_dimension,
        default=os.environ.get("EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION)),
        help=f"embedding vector width (default {DEFAULT_EMBEDDING_DIMENSION})",
    )
    parser.add_argument(
        "--milvus-url",
        default=os.environ.get("MILVUS_URL") or DEFAULT_MILVUS_URL,
        help="Milvus REST v2 base URL",
    )
    parser.add_argument(
        "--token",
        default=None,
        help="Milvus bearer token (defaults to MILVUS_TOKEN or VOID_INDEX_TOKEN)",
    )
    parser.add_argument("--embed-batch", type=int, default=DEFAULT_EMBED_BATCH)
    parser.add_argument("--insert-batch", type=int, default=DEFAULT_INSERT_BATCH)
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="count unique positives and print sample rows without network calls",
    )
    parser.add_argument(
        "--recreate",
        action="store_true",
        help="drop and recreate an existing collection (default refuses)",
    )
    parser.add_argument("--limit", type=int, default=None, help="maximum unique documents to index")
    return parser


def _resolved_dimension(value: str | int) -> int:
    if isinstance(value, int):
        return value
    try:
        dimension = int(value)
    except ValueError as exc:
        raise ValueError(f"EMBEDDING_DIMENSION must be an integer, got {value!r}") from exc
    if dimension <= 0:
        raise ValueError("EMBEDDING_DIMENSION must be positive")
    return dimension


def main(argv: Sequence[str] | None = None) -> int:
    """Run the indexer or its offline dry-run."""
    args = build_parser().parse_args(argv)
    inputs = args.input or [DEFAULT_INPUT]
    try:
        dimension = _resolved_dimension(args.embedding_dimension)
        if args.embed_batch <= 0:
            raise ValueError("embed batch must be positive")
        if args.insert_batch <= 0:
            raise ValueError("insert batch must be positive")
        if args.limit is not None and args.limit <= 0:
            raise ValueError("limit must be positive")
        token = args.token or os.environ.get("MILVUS_TOKEN") or os.environ.get("VOID_INDEX_TOKEN")
        if args.dry_run:
            counts = count_unique_documents(
                inputs,
                limit=args.limit,
                first_rows=FIRST_DRY_RUN_ROWS,
            )
            print(
                json.dumps(
                    {
                        "inputs": [str(path) for path in inputs],
                        "rows": counts.rows,
                        "unique_documents": counts.documents,
                        "duplicates": counts.duplicates,
                        "first_rows": [
                            {
                                "source": document.source,
                                "source_id": document.source_id,
                                "positive": document.content,
                            }
                            for document in (counts.first_rows or [])
                        ],
                        "limit": args.limit,
                        "dry_run": True,
                    },
                    indent=2,
                )
            )
            return 0
        embedder = HttpEmbeddingClient(args.embedding_url, args.embedding_model, dimension)
        milvus = MilvusRestClient(args.milvus_url, dimension, token=token)
        summary = build_index(
            inputs,
            collection=args.collection,
            embedder=embedder,
            milvus=milvus,
            embed_batch=args.embed_batch,
            insert_batch=args.insert_batch,
            dimension=dimension,
            recreate=args.recreate,
            limit=args.limit,
        )
        print(json.dumps(summary, indent=2))
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())

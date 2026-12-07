#!/usr/bin/env python3
"""Mine hard negatives for contrastive training from the live local index.

The miner embeds every query with the OpenAI-compatible embedding endpoint, asks Milvus
for the top-N nearest indexed documents, drops the documents that are already known
positives, and writes the surviving K documents into the ``negatives`` field of each
pair record.

Live contract on this machine:

* embeddings: ``POST {EMBEDDING_URL}/embeddings`` with ``{"model": ..., "input": [...]}``
  answering ``{"data": [{"embedding": [...]}, ...]}``;
* Milvus: ``POST {MILVUS_URL}/v2/vectordb/entities/search`` with the payload used by the
  local Rust indexer, answering ``{"code": 0, "data": [{"id", "distance", "content"}]}`;
* collections: ``POST {MILVUS_URL}/v2/vectordb/collections/list`` answering
  ``{"code": 0, "data": ["<collection>", ...]}``.

A candidate is dropped when its ``(source, source_id)`` identity matches a known
positive, or when its text matches a known positive document. The default ``strict``
scope excludes every positive known anywhere in the input file, which covers positives
that live in another data partition; ``--exclude-positives-from`` adds the positives of
other partition files. The ``query`` scope excludes only the positives of the query
being mined.

Both clients are injected, so the whole pipeline runs offline against the stub clients
with ``--dry-run``. The miner only reads: it never writes to the live index.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import urllib.error
import urllib.request
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from lfm25_embedding_trainer.data import (
    _normalized_text,
    _query_identifier,
    _write_jsonl_atomically,
    make_document_reference,
    read_jsonl,
    validate_negatives,
)

DEFAULT_EMBEDDING_URL = "http://127.0.0.1:1236/v1"
DEFAULT_EMBEDDING_MODEL = "jina-code-embeddings-1.5b-block-gptq-mxfp4-32k"
DEFAULT_EMBEDDING_DIMENSION = 1536
DEFAULT_MILVUS_URL = "http://127.0.0.1:19530"
DEFAULT_K = 7
DEFAULT_N = 50
DEFAULT_NEGATIVE_SCOPE = "strict"
NEGATIVE_SCOPES = ("strict", "query")
STUB_COLLECTION = "dry-run-stub"
MILVUS_SEARCH_PATH = "/v2/vectordb/entities/search"
MILVUS_LIST_PATH = "/v2/vectordb/collections/list"


@dataclass(frozen=True, slots=True)
class MinerConfig:
    """Endpoint configuration read from the environment."""

    embedding_url: str = DEFAULT_EMBEDDING_URL
    embedding_model: str = DEFAULT_EMBEDDING_MODEL
    embedding_dimension: int = DEFAULT_EMBEDDING_DIMENSION
    milvus_url: str = DEFAULT_MILVUS_URL
    query_prefix: str = ""
    api_key: str | None = None


@dataclass(frozen=True, slots=True)
class SearchHit:
    """One indexed candidate returned by the search client."""

    id: str
    score: float
    text: str
    metadata: dict[str, Any]


class EmbeddingClient(Protocol):
    """Turns text into query vectors."""

    def embed(self, texts: Sequence[str]) -> list[list[float]]: ...


class SearchClient(Protocol):
    """Returns indexed candidates for a query vector."""

    def list_collections(self) -> list[str]: ...

    def search(self, collection: str, vector: Sequence[float], limit: int) -> list[SearchHit]: ...


def _post_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float,
    api_key: str | None = None,
) -> dict[str, Any]:
    """Send one JSON POST and return the decoded object."""
    body = json.dumps(payload).encode("utf-8")
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    request = urllib.request.Request(url, data=body, headers=headers, method="POST")
    try:
        with urllib.request.urlopen(request, timeout=timeout) as response:
            raw = response.read().decode("utf-8")
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:200]
        raise RuntimeError(f"{url} failed with HTTP {exc.code}: {detail}") from exc
    except urllib.error.URLError as exc:
        raise RuntimeError(f"{url} is unreachable: {exc.reason}") from exc
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise RuntimeError(f"{url} returned invalid JSON") from exc
    if not isinstance(parsed, dict):
        raise RuntimeError(f"{url} returned a JSON value that is not an object")
    return parsed


class HttpEmbeddingClient:
    """OpenAI-compatible embedding client for the local embedding endpoint."""

    def __init__(self, config: MinerConfig, *, timeout: float = 120.0) -> None:
        self._config = config
        self._timeout = timeout

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        items = list(texts)
        if not items:
            return []
        url = f"{self._config.embedding_url.rstrip('/')}/embeddings"
        payload = _post_json(
            url,
            {"model": self._config.embedding_model, "input": items},
            timeout=self._timeout,
            api_key=self._config.api_key,
        )
        data = payload.get("data")
        if not isinstance(data, list) or len(data) != len(items):
            found = len(data) if isinstance(data, list) else 0
            raise RuntimeError(f"{url} returned {found} embeddings for {len(items)} inputs")
        vectors: list[list[float]] = []
        for item in data:
            if not isinstance(item, dict):
                raise RuntimeError(f"{url} returned a malformed embedding entry")
            vector = item.get("embedding")
            if not isinstance(vector, list) or not vector:
                raise RuntimeError(f"{url} returned a malformed embedding vector")
            if len(vector) != self._config.embedding_dimension:
                raise RuntimeError(
                    f"{url} returned {len(vector)} dimensions, "
                    f"expected {self._config.embedding_dimension}"
                )
            vectors.append([float(value) for value in vector])
        return vectors


def parse_search_hits(payload: dict[str, Any]) -> list[SearchHit]:
    """Parse a Milvus search response, tolerating flat and nested result shapes."""
    code = payload.get("code")
    if isinstance(code, int) and code != 0:
        raise RuntimeError(f"Milvus search failed with code {code}: {payload.get('message')}")
    data = payload.get("data")
    if not isinstance(data, list):
        return []
    hits: list[SearchHit] = []
    for entry in data:
        if isinstance(entry, list):
            entry = entry[0] if entry else None
        if not isinstance(entry, dict):
            continue
        raw_id = entry.get("id")
        metadata = entry.get("metadata")
        hits.append(
            SearchHit(
                id="" if raw_id is None else str(raw_id),
                score=float(entry.get("distance") or 0.0),
                text=str(entry.get("content") or ""),
                metadata=metadata if isinstance(metadata, dict) else {},
            )
        )
    return hits


class MilvusRestClient:
    """Milvus REST client limited to the read-only calls the miner needs."""

    def __init__(self, config: MinerConfig, *, timeout: float = 120.0) -> None:
        self._config = config
        self._timeout = timeout

    def list_collections(self) -> list[str]:
        url = f"{self._config.milvus_url.rstrip('/')}{MILVUS_LIST_PATH}"
        payload = _post_json(url, {}, timeout=self._timeout)
        data = payload.get("data")
        if not isinstance(data, list):
            raise RuntimeError(f"{url} returned a malformed collection list")
        return [str(name) for name in data]

    def search(self, collection: str, vector: Sequence[float], limit: int) -> list[SearchHit]:
        url = f"{self._config.milvus_url.rstrip('/')}{MILVUS_SEARCH_PATH}"
        payload = _post_json(
            url,
            {
                "dbName": "default",
                "collectionName": collection,
                "data": [list(vector)],
                "annsField": "vector",
                "limit": limit,
                "outputFields": ["id", "content", "metadata"],
            },
            timeout=self._timeout,
        )
        return parse_search_hits(payload)


class StubEmbeddingClient:
    """Offline embedding stub with deterministic vectors and no network calls."""

    def __init__(self, dimension: int = 16) -> None:
        self._dimension = dimension

    def embed(self, texts: Sequence[str]) -> list[list[float]]:
        vectors: list[list[float]] = []
        for text in texts:
            digest = hashlib.sha256(text.encode("utf-8")).digest()
            raw = [(digest[index % len(digest)] / 255.0) - 0.5 for index in range(self._dimension)]
            norm = math.sqrt(sum(value * value for value in raw)) or 1.0
            vectors.append([value / norm for value in raw])
        return vectors


class StubSearchClient:
    """Offline search stub that replays a fixed candidate pool.

    The pool starts with the corpus documents, so a caller can prove that the miner
    drops the known positives before it keeps K negatives.
    """

    def __init__(
        self,
        corpus: Sequence[dict[str, str]],
        *,
        collection: str,
        filler_count: int = 64,
    ) -> None:
        self._corpus = list(corpus)
        self._collection = collection
        self._filler_count = filler_count

    def list_collections(self) -> list[str]:
        return [self._collection]

    def search(self, collection: str, vector: Sequence[float], limit: int) -> list[SearchHit]:
        hits = [
            SearchHit(
                id=document["source_id"],
                score=1.0 - index * 0.01,
                text=document["text"],
                metadata={"source": document["source"]},
            )
            for index, document in enumerate(self._corpus)
        ]
        hits.extend(
            SearchHit(
                id=f"stub-negative-{index:04d}",
                score=0.5 - index * 0.001,
                text=f"stub negative document {index}",
                metadata={},
            )
            for index in range(self._filler_count)
        )
        return hits[:limit]


@dataclass(frozen=True, slots=True)
class KnownPositives:
    """Positive document identities and texts known for the dataset."""

    identities_by_query: dict[str, set[tuple[str, str]]]
    texts_by_query: dict[str, set[str]]
    all_identities: set[tuple[str, str]]
    all_texts: set[str]


def collect_known_positives(
    rows: Sequence[dict[str, Any]],
    extra_documents: Sequence[dict[str, str]] = (),
) -> KnownPositives:
    """Collect the positive documents of the dataset, per query and overall."""
    identities_by_query: dict[str, set[tuple[str, str]]] = {}
    texts_by_query: dict[str, set[str]] = {}
    all_identities: set[tuple[str, str]] = set()
    all_texts: set[str] = set()
    for row in rows:
        source = row.get("source")
        source_id = row.get("source_id")
        text = row.get("positive")
        if source is None or source_id is None:
            continue
        query_key = _query_identifier(row)
        identity = (str(source), str(source_id))
        identities_by_query.setdefault(query_key, set()).add(identity)
        all_identities.add(identity)
        if isinstance(text, str) and text.strip():
            normalized = _normalized_text(text)
            texts_by_query.setdefault(query_key, set()).add(normalized)
            all_texts.add(normalized)
    for document in extra_documents:
        all_identities.add((document["source"], document["source_id"]))
        all_texts.add(_normalized_text(document["text"]))
    return KnownPositives(
        identities_by_query=identities_by_query,
        texts_by_query=texts_by_query,
        all_identities=all_identities,
        all_texts=all_texts,
    )


def resolve_collection(
    source: str,
    collections: Sequence[str],
    explicit: str | None,
) -> str:
    """Pick the indexed collection that backs a dataset source."""
    if explicit:
        return explicit
    if not collections:
        raise RuntimeError("the index returned no collections; pass --collection")
    if source in collections:
        return source
    matches = sorted(name for name in collections if name.startswith(f"{source}_"))
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        joined = ", ".join(matches)
        raise RuntimeError(f"source {source!r} matches several collections: {joined}")
    if len(collections) == 1:
        return collections[0]
    raise RuntimeError(f"source {source!r} matches no collection; pass --collection")


def mine_pairs(
    rows: Sequence[dict[str, Any]],
    *,
    embedder: EmbeddingClient,
    searcher: SearchClient,
    config: MinerConfig,
    k: int = DEFAULT_K,
    n: int = DEFAULT_N,
    collection: str | None = None,
    negative_scope: str = DEFAULT_NEGATIVE_SCOPE,
    extra_positive_documents: Sequence[dict[str, str]] = (),
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Add mined hard negatives to every pair row.

    Returns the augmented rows and a summary of what was mined. A candidate is dropped
    when it repeats a known positive document, and at most ``k`` candidates survive per
    row out of the ``n`` nearest documents.
    """
    if k < 1:
        raise ValueError("k must be at least 1")
    if n < k:
        raise ValueError("n must be at least k so the candidate pool can fill the negative list")
    if negative_scope not in NEGATIVE_SCOPES:
        raise ValueError(f"negative scope must be one of {', '.join(NEGATIVE_SCOPES)}")
    if not rows:
        raise ValueError("input dataset is empty")
    known = collect_known_positives(rows, extra_positive_documents)
    collections = searcher.list_collections()
    resolved: dict[str, str] = {}
    augmented: list[dict[str, Any]] = []
    excluded_identity = 0
    excluded_text = 0
    excluded_empty = 0
    total_negatives = 0
    rows_full = 0
    used_collections: set[str] = set()
    for row in rows:
        source = str(row.get("source", ""))
        target = resolved.get(source)
        if target is None:
            target = resolve_collection(source, collections, collection)
            resolved[source] = target
        used_collections.add(target)
        query = row.get("query")
        if not isinstance(query, str) or not query.strip():
            raise ValueError("pair row has an empty query")
        vectors = embedder.embed([config.query_prefix + query])
        if not vectors:
            raise RuntimeError("the embedding client returned no vector for the query")
        vector = vectors[0]
        hits = searcher.search(target, vector, n)
        query_key = _query_identifier(row)
        if negative_scope == "strict":
            identities = known.all_identities
            texts = known.all_texts
        else:
            identities = known.identities_by_query.get(query_key, set())
            texts = known.texts_by_query.get(query_key, set())
        negatives: list[dict[str, str]] = []
        seen: set[tuple[str, str]] = set()
        for hit in hits:
            candidate_source = str(hit.metadata.get("source") or target)
            identity = (candidate_source, hit.id)
            if identity in identities:
                excluded_identity += 1
                continue
            if not hit.text.strip():
                excluded_empty += 1
                continue
            if _normalized_text(hit.text) in texts:
                excluded_text += 1
                continue
            if identity in seen:
                continue
            seen.add(identity)
            negatives.append(make_document_reference(candidate_source, hit.id, hit.text))
            if len(negatives) == k:
                break
        augmented_row = dict(row)
        augmented_row["negatives"] = negatives
        validate_negatives(augmented_row, line_number=len(augmented) + 1)
        augmented.append(augmented_row)
        total_negatives += len(negatives)
        rows_full += 1 if len(negatives) == k else 0
    summary = {
        "rows": len(augmented),
        "negatives": total_negatives,
        "rows_with_k_negatives": rows_full,
        "rows_short_of_k": len(augmented) - rows_full,
        "excluded_identity": excluded_identity,
        "excluded_text": excluded_text,
        "excluded_empty": excluded_empty,
        "collections": sorted(used_collections),
        "k": k,
        "n": n,
        "negative_scope": negative_scope,
    }
    return augmented, summary


def read_env_file(path: Path) -> dict[str, str]:
    """Read a simple KEY=VALUE environment file."""
    if not path.is_file():
        raise FileNotFoundError(f"env file not found: {path}")
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if stripped.startswith("export "):
            stripped = stripped.removeprefix("export ").strip()
        name, separator, value = stripped.partition("=")
        if not separator:
            continue
        name = name.strip()
        value = value.strip()
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        if name:
            values[name] = value
    return values


def build_parser() -> argparse.ArgumentParser:
    """Build the command line interface of the miner."""
    parser = argparse.ArgumentParser(
        description="Mine hard negatives from the local index into pair records.",
    )
    parser.add_argument("input", type=Path, help="pair JSONL file to read")
    parser.add_argument("output", type=Path, help="augmented pair JSONL file to write")
    parser.add_argument(
        "--k",
        type=int,
        default=DEFAULT_K,
        help=f"negatives kept per query (default {DEFAULT_K})",
    )
    parser.add_argument(
        "--n",
        type=int,
        default=DEFAULT_N,
        help=f"nearest candidates searched per query (default {DEFAULT_N})",
    )
    parser.add_argument(
        "--env-file",
        type=Path,
        default=None,
        help="file with EMBEDDING_URL, EMBEDDING_MODEL, EMBEDDING_DIMENSION and MILVUS_URL",
    )
    parser.add_argument(
        "--collection",
        default=None,
        help="index collection to search; defaults to the collection matching the pair source",
    )
    parser.add_argument(
        "--negative-scope",
        choices=NEGATIVE_SCOPES,
        default=DEFAULT_NEGATIVE_SCOPE,
        help=(
            "strict excludes every known positive in the dataset, "
            "query excludes only the positives of the mined query"
        ),
    )
    parser.add_argument(
        "--exclude-positives-from",
        action="append",
        type=Path,
        default=[],
        help="pair file whose positives must not become negatives; repeat for other partitions",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="run offline against the stub clients without touching the network",
    )
    parser.add_argument(
        "--timeout",
        type=float,
        default=120.0,
        help="per-request timeout in seconds (default 120)",
    )
    return parser


def _document_from_row(row: dict[str, Any]) -> dict[str, str] | None:
    """Build a document reference from a pair row, or None when the row has no identity."""
    source = row.get("source")
    source_id = row.get("source_id")
    text = row.get("positive")
    if source is None or source_id is None or not isinstance(text, str) or not text.strip():
        return None
    return make_document_reference(source, source_id, text)


def main(argv: Sequence[str] | None = None) -> int:
    """Run the miner and write the augmented pair file."""
    args = build_parser().parse_args(argv)
    env = read_env_file(args.env_file) if args.env_file else {}

    def setting(name: str, default: str) -> str:
        value = os.environ.get(name) or env.get(name)
        return default if value in (None, "") else value

    dimension = setting("EMBEDDING_DIMENSION", str(DEFAULT_EMBEDDING_DIMENSION))
    config = MinerConfig(
        embedding_url=setting("EMBEDDING_URL", DEFAULT_EMBEDDING_URL),
        embedding_model=setting("EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL),
        embedding_dimension=int(dimension) if dimension.isdigit() else DEFAULT_EMBEDDING_DIMENSION,
        milvus_url=setting("MILVUS_URL", DEFAULT_MILVUS_URL),
        query_prefix=setting("EMBEDDING_QUERY_PREFIX", ""),
        api_key=setting("EMBEDDING_API_KEY", "") or setting("VOID_INDEX_TOKEN", "") or None,
    )
    try:
        rows = list(read_jsonl(args.input))
        if not rows:
            raise ValueError("input dataset is empty")
        extra_documents = []
        for path in args.exclude_positives_from:
            for row in read_jsonl(path):
                document = _document_from_row(row)
                if document is not None:
                    extra_documents.append(document)
        if args.dry_run:
            corpus = [
                document
                for document in (_document_from_row(row) for row in rows)
                if document is not None
            ]
            collection = args.collection or setting("MILVUS_COLLECTION", STUB_COLLECTION)
            embedder: EmbeddingClient = StubEmbeddingClient()
            searcher: SearchClient = StubSearchClient(
                corpus,
                collection=collection,
                filler_count=max(args.n, args.k),
            )
        else:
            collection = args.collection
            embedder = HttpEmbeddingClient(config, timeout=args.timeout)
            searcher = MilvusRestClient(config, timeout=args.timeout)
        augmented, summary = mine_pairs(
            rows,
            embedder=embedder,
            searcher=searcher,
            config=config,
            k=args.k,
            n=args.n,
            collection=collection,
            negative_scope=args.negative_scope,
            extra_positive_documents=extra_documents,
        )
    except (FileNotFoundError, RuntimeError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    _write_jsonl_atomically(augmented, args.output)
    summary["output"] = str(args.output)
    summary["dry_run"] = bool(args.dry_run)
    print(json.dumps(summary, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

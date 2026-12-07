#!/usr/bin/env python3
"""Mine hard negatives with our own trained dense embedding checkpoint.

Self-contained mining: the retriever is the local embedding model itself, so no
Milvus and no external reranker are involved. Rows are read from JSONL, the
corpus is deduplicated on ``(source, source_id)`` (first positive wins), every
corpus document and every query is embedded with the trained encoder, and the
top-k most similar non-positive documents become the negatives of a query.

Input row schema::

    {"query", "positive", "source", "source_id", "query_id"?, "group_id"?}

Output row schema: the input row plus::

    {"negatives": [{"source", "source_id", "text"}, ...]}

Exclusions under the default negative scope ``strict``:

* identity: the query's own positive key plus the positive keys of every
  ``--exclude-positives-from`` partition,
* text: whitespace-collapsed, lowercased equality with the query's own
  positive text or with a positive text of an excluded partition.
"""

from __future__ import annotations

import argparse
import contextlib
import itertools
import json
import os
import sys
import tempfile
from collections.abc import Iterable, Iterator, Sequence
from pathlib import Path
from typing import Any

PROGRESS_EVERY = 2000
NEGATIVE_SCOPES = ("strict", "loose", "own")


def normalize_text(text: str) -> str:
    """Whitespace-collapsed, lowercased text used for text-identity exclusion."""
    return " ".join(str(text).split()).lower()


def iter_jsonl(paths: Sequence[str | os.PathLike[str]]) -> Iterator[dict[str, Any]]:
    """Yield one parsed object per non-empty line of each JSONL file."""
    for path in paths:
        with open(path, encoding="utf-8") as handle:
            for lineno, line in enumerate(handle, start=1):
                line = line.strip()
                if not line:
                    continue
                try:
                    row = json.loads(line)
                except json.JSONDecodeError as exc:
                    raise ValueError(f"{path}:{lineno}: invalid JSON ({exc})") from exc
                if not isinstance(row, dict):
                    raise ValueError(f"{path}:{lineno}: expected a JSON object")
                yield row


def row_key(row: dict[str, Any]) -> tuple[str, str]:
    """Identity key of a row: its ``(source, source_id)`` pair as strings."""
    return (str(row.get("source", "")), str(row.get("source_id", "")))


def scan_corpus(
    rows: Iterable[dict[str, Any]],
) -> tuple[int, list[str], list[tuple[str, str]]]:
    """Count the rows and build the unique corpus, first positive wins per key.

    Returns the row count, the document texts and the matching
    ``(source, source_id)`` keys.
    """
    texts: list[str] = []
    keys: list[tuple[str, str]] = []
    seen: set[tuple[str, str]] = set()
    row_count = 0
    for row in rows:
        row_count += 1
        text = row.get("positive")
        if not isinstance(text, str) or not text:
            continue
        key = row_key(row)
        if key in seen:
            continue
        seen.add(key)
        texts.append(text)
        keys.append(key)
    return row_count, texts, keys


def build_corpus(rows: Iterable[dict[str, Any]]) -> tuple[list[str], list[tuple[str, str]]]:
    """Build the unique corpus from row positives, first positive wins per key.

    Returns the document texts and the matching ``(source, source_id)`` keys.
    """
    _, texts, keys = scan_corpus(rows)
    return texts, keys


def merge_corpus(
    texts: list[str],
    keys: list[tuple[str, str]],
    extra_rows: Iterable[dict[str, Any]],
) -> tuple[list[str], list[tuple[str, str]]]:
    """Append the documents of ``extra_rows`` to an existing corpus, first wins."""
    extra_texts, extra_keys = build_corpus(extra_rows)
    seen = set(keys)
    for text, key in zip(extra_texts, extra_keys, strict=True):
        if key in seen:
            continue
        seen.add(key)
        texts.append(text)
        keys.append(key)
    return texts, keys


def load_partition(
    paths: Sequence[str | os.PathLike[str]],
) -> tuple[set[tuple[str, str]], set[str]]:
    """Collect the positive keys and normalized positive texts of a partition."""
    keys: set[tuple[str, str]] = set()
    texts: set[str] = set()
    for row in iter_jsonl(paths):
        keys.add(row_key(row))
        positive = row.get("positive")
        if isinstance(positive, str) and positive:
            texts.add(normalize_text(positive))
    return keys, texts


def _backend_of(sample: Any) -> str:
    """Return ``"torch"`` for torch tensors, ``"numpy`` for array-likes."""
    return "torch" if type(sample).__module__.split(".")[0] == "torch" else "numpy"


def _normalize_matrix(matrix: Any, backend: str, np: Any) -> Any:
    """L2-normalize the rows of an embedding matrix in place."""
    if backend == "torch":
        norms = matrix.norm(dim=1, keepdim=True).clamp_min(1e-12)
        matrix.div_(norms)
        return matrix
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    norms = np.where(norms == 0.0, 1.0, norms)
    matrix /= norms
    return matrix


def embed_texts(
    encoder: Any,
    texts: Sequence[str],
    *,
    prompt_name: str,
    batch_size: int,
    np: Any,
) -> tuple[Any, str]:
    """Embed texts in batches, returning the normalized matrix and its backend.

    The batches are copied into one preallocated matrix so a corpus of a few
    hundred thousand documents does not need a second full-size copy.
    """
    if not texts:
        return np.zeros((0, 0), dtype=np.float32), "numpy"

    matrix: Any = None
    backend = "numpy"
    for start in range(0, len(texts), batch_size):
        vectors = encoder.encode(list(texts[start : start + batch_size]), prompt_name=prompt_name)
        backend = _backend_of(vectors)
        if backend == "torch":
            vectors = vectors.detach()
        if matrix is None:
            first = vectors if backend == "torch" else np.asarray(vectors, dtype=np.float32)
            shape = (len(texts), int(first.shape[1]))
            matrix = (
                first.new_empty(shape) if backend == "torch" else np.empty(shape, dtype=np.float32)
            )
            matrix[: first.shape[0]] = first
        else:
            block = vectors if backend == "torch" else np.asarray(vectors, dtype=np.float32)
            stop = start + int(block.shape[0])
            matrix[start:stop] = block

    return _normalize_matrix(matrix, backend, np), backend


def _topk(scores: Any, k: int, np: Any, backend: str) -> tuple[Any, Any]:
    """Return the top-k indices and scores of every row of a score matrix."""
    columns = int(scores.shape[1])
    if columns == 0:
        return np.zeros((int(scores.shape[0]), 0), dtype=np.int64), np.zeros(
            (int(scores.shape[0]), 0), dtype=np.float32
        )
    k = max(1, min(k, columns))
    if backend == "torch":
        values, indices = scores.topk(k, dim=1, sorted=True)
        return indices.cpu().numpy(), values.cpu().numpy()

    partition = np.argpartition(-scores, kth=k - 1, axis=1)[:, :k]
    values = np.take_along_axis(scores, partition, axis=1)
    order = np.argsort(-values, axis=1, kind="stable")
    return np.take_along_axis(partition, order, axis=1), np.take_along_axis(values, order, axis=1)


def mine_negatives_iter(
    rows: Iterable[dict[str, Any]],
    encoder: Any,
    *,
    np: Any,
    k: int = 50,
    n: int = 7,
    excluded_keys: Sequence[set[tuple[str, str]]] = (),
    excluded_texts: Sequence[set[str]] = (),
    exclude_own_text: bool = True,
    corpus: tuple[list[str], list[tuple[str, str]]] | None = None,
    corpus_rows: Iterable[dict[str, Any]] = (),
    doc_batch: int = 64,
    query_batch: int = 128,
    progress_every: int = PROGRESS_EVERY,
    stderr: Any = None,
    stats: dict[str, int] | None = None,
) -> Iterator[dict[str, Any]]:
    """Yield one output row per input row, with its hard negatives attached.

    The encoder is duck-typed: it only needs
    ``encode(texts, *, prompt_name)`` returning an array-like of shape (n, d).
    ``np`` is injected so tests can supply their own numpy module.
    """
    stream = stderr if stderr is not None else sys.stderr
    if corpus is None:
        materialised = list(rows)
        corpus = build_corpus(materialised)
        rows = materialised
    corpus_texts, corpus_keys = corpus
    if corpus_rows:
        corpus_texts, corpus_keys = merge_corpus(corpus_texts, corpus_keys, corpus_rows)

    counters = stats if stats is not None else {}
    counters.setdefault("queries", 0)
    counters.setdefault("negatives", 0)
    counters.setdefault("excluded_identity", 0)
    counters.setdefault("excluded_text", 0)
    counters.setdefault("shortfall", 0)

    if not corpus_texts:
        return

    corpus_norm = [normalize_text(text) for text in corpus_texts]
    doc_matrix, backend = embed_texts(
        encoder, corpus_texts, prompt_name="document", batch_size=doc_batch, np=np
    )

    chunk: list[dict[str, Any]] = []
    processed = 0
    reported = 0
    for row in rows:
        chunk.append(row)
        if len(chunk) < query_batch:
            continue
        yield from _mine_chunk(
            chunk,
            encoder,
            np=np,
            k=k,
            n=n,
            excluded_keys=excluded_keys,
            excluded_texts=excluded_texts,
            exclude_own_text=exclude_own_text,
            corpus_texts=corpus_texts,
            corpus_keys=corpus_keys,
            corpus_norm=corpus_norm,
            doc_matrix=doc_matrix,
            backend=backend,
            stats=counters,
            query_batch=query_batch,
        )
        processed += len(chunk)
        chunk = []
        if progress_every and processed - reported >= progress_every:
            reported = processed
            _report_progress(stream, processed, counters)

    if chunk:
        yield from _mine_chunk(
            chunk,
            encoder,
            np=np,
            k=k,
            n=n,
            excluded_keys=excluded_keys,
            excluded_texts=excluded_texts,
            exclude_own_text=exclude_own_text,
            corpus_texts=corpus_texts,
            corpus_keys=corpus_keys,
            corpus_norm=corpus_norm,
            doc_matrix=doc_matrix,
            backend=backend,
            stats=counters,
            query_batch=query_batch,
        )
        processed += len(chunk)
    if progress_every and processed > reported:
        _report_progress(stream, processed, counters)


def _mine_chunk(
    chunk: Sequence[dict[str, Any]],
    encoder: Any,
    *,
    np: Any,
    k: int,
    n: int,
    excluded_keys: Sequence[set[tuple[str, str]]],
    excluded_texts: Sequence[set[str]],
    exclude_own_text: bool,
    corpus_texts: Sequence[str],
    corpus_keys: Sequence[tuple[str, str]],
    corpus_norm: Sequence[str],
    doc_matrix: Any,
    backend: str,
    stats: dict[str, int],
    query_batch: int,
) -> Iterator[dict[str, Any]]:
    """Score one chunk of queries against the corpus and emit the output rows."""
    queries = [str(row.get("query", "")) for row in chunk]
    query_matrix, _ = embed_texts(
        encoder, queries, prompt_name="query", batch_size=query_batch, np=np
    )
    scores = query_matrix @ doc_matrix.T
    indices, _ = _topk(scores, k, np, backend)

    for offset, row in enumerate(chunk):
        own_key = row_key(row)
        own_text = normalize_text(str(row.get("positive", "")))
        negatives: list[dict[str, Any]] = []
        for slot in range(indices.shape[1]):
            doc_index = int(indices[offset][slot])
            key = corpus_keys[doc_index]
            if key == own_key or any(key in part for part in excluded_keys):
                stats["excluded_identity"] += 1
                continue
            if (exclude_own_text and corpus_norm[doc_index] == own_text) or any(
                corpus_norm[doc_index] in part for part in excluded_texts
            ):
                stats["excluded_text"] += 1
                continue
            negatives.append(
                {"source": key[0], "source_id": key[1], "text": corpus_texts[doc_index]}
            )
            if len(negatives) >= n:
                break
        stats["negatives"] += len(negatives)
        stats["queries"] += 1
        if len(negatives) < n:
            stats["shortfall"] += 1
        out_row = dict(row)
        out_row["negatives"] = negatives
        yield out_row


def _report_progress(stream: Any, processed: int, counters: dict[str, int]) -> None:
    """Print the progress line with counts and exclusion totals."""
    print(
        f"queries={processed} negatives={counters['negatives']} "
        f"excluded_identity={counters['excluded_identity']} "
        f"excluded_text={counters['excluded_text']} "
        f"shortfall={counters['shortfall']}",
        file=stream,
    )


def mine_negatives(
    rows: Sequence[dict[str, Any]],
    encoder: Any,
    *,
    np: Any,
    k: int = 50,
    n: int = 7,
    excluded_keys: Sequence[set[tuple[str, str]]] = (),
    excluded_texts: Sequence[set[str]] = (),
    exclude_own_text: bool = True,
    corpus_rows: Iterable[dict[str, Any]] = (),
    doc_batch: int = 64,
    query_batch: int = 128,
    progress_every: int = PROGRESS_EVERY,
    stderr: Any = None,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Attach hard negatives to every row and return the rows with statistics."""
    counters: dict[str, int] = {
        "queries": 0,
        "negatives": 0,
        "excluded_identity": 0,
        "excluded_text": 0,
        "shortfall": 0,
    }
    output = list(
        mine_negatives_iter(
            rows,
            encoder,
            np=np,
            k=k,
            n=n,
            excluded_keys=excluded_keys,
            excluded_texts=excluded_texts,
            exclude_own_text=exclude_own_text,
            corpus_rows=corpus_rows,
            doc_batch=doc_batch,
            query_batch=query_batch,
            progress_every=progress_every,
            stderr=stderr,
            stats=counters,
        )
    )
    return output, counters


def write_jsonl(rows: Iterable[dict[str, Any]], output_path: str | os.PathLike[str]) -> None:
    """Write rows to a temporary file and atomically rename it into place."""
    target = Path(output_path)
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        "w",
        encoding="utf-8",
        dir=str(target.parent),
        prefix=f".{target.name}.",
        suffix=".tmp",
        delete=False,
    ) as handle:
        tmp_name = handle.name
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
        handle.flush()
        os.fsync(handle.fileno())
    try:
        os.replace(tmp_name, target)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _load_encoder(model_path: str, device: str) -> Any:
    """Build the encoder; the import is deferred because it pulls in torch."""
    from lfm25_embedding_trainer.modeling import EmbeddingEncoder

    return EmbeddingEncoder(model_path, device)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Mine hard negatives with the local trained dense embedding checkpoint.",
    )
    parser.add_argument(
        "--input",
        action="append",
        required=True,
        metavar="JSONL",
        help="Input JSONL partition (repeatable).",
    )
    parser.add_argument("--output", required=True, help="Output JSONL path.")
    parser.add_argument(
        "--model", required=True, help="Path to the EmbeddingEncoder checkpoint directory."
    )
    parser.add_argument("--device", default="cuda", help="Encoder device (default: cuda).")
    parser.add_argument("--k", type=int, default=50, help="Candidates retrieved per query.")
    parser.add_argument("--n", type=int, default=7, help="Negatives kept per query.")
    parser.add_argument(
        "--negative-scope",
        default="strict",
        help=(
            "strict: exclude the own positive by identity and text plus every "
            "--exclude-positives-from partition; loose: identity only, no text "
            "match; own: ignore the extra partitions (default: strict)."
        ),
    )
    parser.add_argument(
        "--exclude-positives-from",
        action="append",
        default=[],
        metavar="JSONL",
        help="JSONL partition whose positives are excluded (repeatable).",
    )
    parser.add_argument(
        "--corpus-from",
        action="append",
        default=[],
        metavar="JSONL",
        help="Extra JSONL file contributing corpus documents (repeatable).",
    )
    parser.add_argument("--doc-batch", type=int, default=64, help="Document embedding batch size.")
    parser.add_argument("--query-batch", type=int, default=128, help="Query embedding batch size.")
    parser.add_argument(
        "--limit", type=int, default=0, help="Only mine the first N rows (0 = all)."
    )
    parser.add_argument(
        "--dry-run", action="store_true", help="Report statistics without writing output."
    )
    parser.add_argument("--seed", type=int, default=42, help="Random seed (default: 42).")
    return parser.parse_args(argv)


def iter_limited(
    paths: Sequence[str | os.PathLike[str]],
    limit: int,
) -> Iterator[dict[str, Any]]:
    """Stream rows from the input partitions, stopping after ``limit`` rows."""
    for seen, row in enumerate(iter_jsonl(paths)):
        if limit and limit > 0 and seen >= limit:
            return
        yield row


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    import numpy as np

    np.random.seed(args.seed)

    try:
        input_rows, corpus_texts, corpus_keys = scan_corpus(iter_limited(args.input, args.limit))
    except (OSError, ValueError) as exc:
        print(f"input error: {exc}", file=sys.stderr)
        return 2
    if not input_rows:
        print("no input rows", file=sys.stderr)
        return 1

    try:
        corpus_extra = list(iter_jsonl(args.corpus_from)) if args.corpus_from else []
    except (OSError, ValueError) as exc:
        print(f"corpus error: {exc}", file=sys.stderr)
        return 2
    if corpus_extra:
        corpus_texts, corpus_keys = merge_corpus(corpus_texts, corpus_keys, corpus_extra)

    scope = args.negative_scope
    if scope not in NEGATIVE_SCOPES:
        print(f"warning: unknown negative scope {scope!r}, using strict", file=sys.stderr)
        scope = "strict"

    excluded_keys: list[set[tuple[str, str]]] = []
    excluded_texts: list[set[str]] = []
    exclude_own_text = scope != "loose"
    if args.exclude_positives_from and scope in ("strict", "loose"):
        try:
            part_keys, part_texts = load_partition(args.exclude_positives_from)
        except (OSError, ValueError) as exc:
            print(f"exclusion error: {exc}", file=sys.stderr)
            return 2
        excluded_keys.append(part_keys)
        if scope == "strict":
            excluded_texts.append(part_texts)

    try:
        encoder = _load_encoder(args.model, args.device)
    except Exception as exc:  # noqa: BLE001 - encoder failures must be visible
        print(f"encoder error: {exc}", file=sys.stderr)
        return 2

    if args.dry_run:
        preview = list(itertools.islice(iter_limited(args.input, args.limit), 3))
        try:
            doc_matrix, backend = embed_texts(
                encoder,
                corpus_texts,
                prompt_name="document",
                batch_size=args.doc_batch,
                np=np,
            )
            query_matrix, _ = embed_texts(
                encoder,
                [str(row.get("query", "")) for row in preview],
                prompt_name="query",
                batch_size=args.query_batch,
                np=np,
            )
        except Exception as exc:  # noqa: BLE001 - encoder failures must be visible
            print(f"encoder error: {exc}", file=sys.stderr)
            return 2
        print(f"corpus_size={len(corpus_texts)}")
        print(f"positives_count={input_rows}")
        for offset, row in enumerate(preview):
            scores = query_matrix[offset] @ doc_matrix.T
            indices, values = _topk(scores.reshape(1, -1), 5, np, backend)
            print(f"query[{offset}] {row.get('query', '')}")
            for slot in range(indices.shape[1]):
                doc_index = int(indices[0][slot])
                source, source_id = corpus_keys[doc_index]
                print(f"  source={source} source_id={source_id} score={float(values[0][slot]):.6f}")
        return 0

    counters: dict[str, int] = {
        "queries": 0,
        "negatives": 0,
        "excluded_identity": 0,
        "excluded_text": 0,
        "shortfall": 0,
    }
    try:
        write_jsonl(
            mine_negatives_iter(
                iter_limited(args.input, args.limit),
                encoder,
                np=np,
                k=args.k,
                n=args.n,
                excluded_keys=excluded_keys,
                excluded_texts=excluded_texts,
                exclude_own_text=exclude_own_text,
                corpus=(corpus_texts, corpus_keys),
                doc_batch=args.doc_batch,
                query_batch=args.query_batch,
                stats=counters,
            ),
            args.output,
        )
    except Exception as exc:  # noqa: BLE001 - encoder failures must be visible
        print(f"encoder error: {exc}", file=sys.stderr)
        return 2

    print(
        f"wrote {counters['queries']} rows to {args.output} negatives={counters['negatives']} "
        f"excluded_identity={counters['excluded_identity']} "
        f"excluded_text={counters['excluded_text']} shortfall={counters['shortfall']}",
        file=sys.stderr,
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())

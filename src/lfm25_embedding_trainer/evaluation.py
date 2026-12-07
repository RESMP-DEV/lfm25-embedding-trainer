"""Retrieval evaluation against a real candidate corpus.

The harness scores every query against a candidate corpus rather than against the
positives alone, so a win means real retrieval instead of a multiple choice over
the labeled pairs. It reports best-rank MRR and best-rank recall next to
multi-positive recall, breaks the numbers down per source, and writes a JSON
artifact that states the definition of every metric it reports.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Protocol

import numpy as np

from .data import _query_identifier, _stable_id, read_jsonl

DocumentKey = tuple[str, str]
QueryKey = tuple[str, str]

CORPUS_TEXT_FIELDS: tuple[str, ...] = ("positive", "text", "content", "document")

METRIC_DEFINITIONS: dict[str, str] = {
    "queries": "Number of distinct queries scored.",
    "mrr": (
        "Mean reciprocal rank of the best-ranked relevant document of each query over the "
        "candidate corpus (best-rank MRR)."
    ),
    "recall_at_k": (
        "Share of queries whose best-ranked relevant document falls inside the top k of the "
        "candidate corpus. This is best-rank recall, not multi-positive recall."
    ),
    "multi_positive_recall_at_k": (
        "For each query, the fraction of that query's relevant documents that appear inside "
        "the top k of the candidate corpus, averaged over queries. A query with three "
        "relevant documents contributes 1/3 when only one of them is inside the top k."
    ),
    "relevant_documents": "Number of distinct documents that are relevant to at least one query.",
    "distractors": (
        "Candidate corpus documents that are not relevant to any query, so a ranking has to "
        "separate them from the relevant documents."
    ),
    "per_source": "The same metrics computed over the queries of one source only.",
    "ties": (
        "Ranks break ties by corpus order, so a document that ties with another one is "
        "ordered by its position in the candidate corpus."
    ),
}


class Encoder(Protocol):
    def encode(
        self,
        texts: list[str],
        max_length: int = 512,
        prompt_name: Literal["query", "document"] = "document",
    ) -> np.ndarray: ...


class RerankerScorer(Protocol):
    """A cross-encoder that scores (query, document) pairs by relevance."""

    def score_pairs(self, pairs: Sequence[tuple[str, str]]) -> Sequence[float]: ...


@dataclass(frozen=True)
class _EvaluationData:
    documents: dict[DocumentKey, str]
    queries: dict[QueryKey, str]
    relevant: dict[QueryKey, set[DocumentKey]]
    rows: int


def _load_pairs(rows: Sequence[Mapping[str, Any]]) -> _EvaluationData:
    documents: dict[DocumentKey, str] = {}
    queries: dict[QueryKey, str] = {}
    relevant: dict[QueryKey, set[DocumentKey]] = {}
    for line_number, row in enumerate(rows, 1):
        source = _stable_id(row.get("source"), label=f"pair row {line_number} source")
        document_id = _stable_id(row.get("source_id"), label=f"pair row {line_number} source ID")
        query = row.get("query")
        positive = row.get("positive")
        if not isinstance(query, str) or not query.strip():
            raise ValueError(f"pair row {line_number} has an empty query")
        if not isinstance(positive, str) or not positive.strip():
            raise ValueError(f"pair row {line_number} has an empty positive document")
        query_key = (source, _query_identifier(row))
        document_key = (source, document_id)
        previous_query = queries.setdefault(query_key, query)
        if previous_query != query:
            raise ValueError(f"query identity {query_key!r} maps to multiple query texts")
        previous_document = documents.setdefault(document_key, positive)
        if previous_document != positive:
            raise ValueError(f"document identity {document_key!r} maps to multiple texts")
        relevant.setdefault(query_key, set()).add(document_key)
    return _EvaluationData(documents=documents, queries=queries, relevant=relevant, rows=len(rows))


def _load_corpus(path: Path) -> dict[DocumentKey, str]:
    documents: dict[DocumentKey, str] = {}
    for line_number, row in enumerate(read_jsonl(path), 1):
        source = _stable_id(row.get("source"), label=f"corpus row {line_number} source")
        raw_document_id = row.get("source_id", row.get("id"))
        document_id = _stable_id(raw_document_id, label=f"corpus row {line_number} source ID")
        text = None
        for field in CORPUS_TEXT_FIELDS:
            value = row.get(field)
            if isinstance(value, str) and value.strip():
                text = value
                break
        if text is None:
            raise ValueError(f"corpus row {line_number} has no document text")
        key = (source, document_id)
        previous = documents.setdefault(key, text)
        if previous != text:
            raise ValueError(f"corpus document identity {key!r} maps to multiple texts")
    if not documents:
        raise ValueError(f"candidate corpus {path} is empty")
    return documents


def _build_corpus(
    pair_documents: Mapping[DocumentKey, str],
    relevant: Mapping[QueryKey, set[DocumentKey]],
    corpus_path: Path | None,
    corpus_mode: Literal["augment", "replace"],
) -> tuple[dict[DocumentKey, str], int]:
    """Return the candidate corpus and the number of documents it adds."""
    if corpus_path is None:
        return dict(pair_documents), 0
    pool = _load_corpus(corpus_path)
    if corpus_mode == "replace":
        missing = sorted({key for documents in relevant.values() for key in documents} - set(pool))
        if missing:
            raise ValueError(
                f"candidate corpus {corpus_path} is missing {len(missing)} relevant documents, "
                f"the first one is {missing[0]!r}"
            )
        return pool, len(pool) - len(set(pool) & set(pair_documents))
    corpus = dict(pair_documents)
    for key, text in pool.items():
        existing = corpus.get(key)
        if existing is not None and existing != text:
            raise ValueError(f"candidate corpus document identity {key!r} maps to multiple texts")
        corpus[key] = text
    return corpus, len(pool)


def _aggregate(records: Sequence[Mapping[str, Any]], ks: Sequence[int]) -> dict[str, float]:
    if not records:
        return {}
    best_ranks = [record["best_rank"] for record in records]
    metrics: dict[str, float] = {
        "queries": float(len(records)),
        "mrr": float(np.mean([1.0 / rank for rank in best_ranks])),
    }
    for k in ks:
        metrics[f"recall_at_{k}"] = float(np.mean([rank <= k for rank in best_ranks]))
        metrics[f"multi_positive_recall_at_{k}"] = float(
            np.mean([record["hits"][k] / record["relevant"] for record in records])
        )
    return metrics


def _num_candidates_summary(counts: Sequence[int]) -> dict[str, float]:
    values = np.asarray(counts, dtype=np.float64)
    return {
        "min": float(values.min()),
        "mean": float(np.mean(values)),
        "median": float(np.median(values)),
        "max": float(values.max()),
        "total_scored_pairs": float(values.sum()),
    }


def evaluate_retrieval(
    model: Encoder,
    pairs_path: Path,
    *,
    corpus_path: Path | None = None,
    corpus_mode: Literal["augment", "replace"] = "augment",
    batch_size: int = 32,
    ks: Sequence[int] = (1, 5, 10),
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Score queries against a candidate corpus and report retrieval metrics.

    ``corpus_path`` adds a candidate pool to the positives (``augment``) or replaces the
    corpus with it (``replace``). ``output_path`` writes a JSON artifact that states
    the definition of every metric in the report.
    """
    rows = list(read_jsonl(pairs_path))
    if not rows:
        raise ValueError("evaluation pair file is empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if corpus_mode not in {"augment", "replace"}:
        raise ValueError("corpus_mode must be augment or replace")
    cutoffs = sorted({int(k) for k in ks})
    if not cutoffs or cutoffs[0] < 1:
        raise ValueError("ks must contain positive cutoffs")

    data = _load_pairs(rows)
    corpus, pool_documents = _build_corpus(data.documents, data.relevant, corpus_path, corpus_mode)
    corpus_ids = list(corpus)
    corpus_texts = list(corpus.values())
    target_by_id = {key: index for index, key in enumerate(corpus_ids)}

    def batched(texts: list[str], prompt_name: Literal["query", "document"]) -> np.ndarray:
        return np.concatenate(
            [
                model.encode(texts[i : i + batch_size], prompt_name=prompt_name)
                for i in range(0, len(texts), batch_size)
            ]
        )

    document_vectors = batched(corpus_texts, "document")
    query_ids = list(data.queries)
    query_vectors = batched(list(data.queries.values()), "query")

    records: list[dict[str, Any]] = []
    for query_vector, query_id in zip(query_vectors, query_ids, strict=True):
        order = np.argsort(-(document_vectors @ query_vector), kind="stable")
        inverse_order = np.empty_like(order)
        inverse_order[order] = np.arange(len(order))
        relevant_documents = data.relevant[query_id]
        ranks = {key: int(inverse_order[target_by_id[key]]) + 1 for key in relevant_documents}
        best_rank = min(ranks.values())
        records.append(
            {
                "query": query_id,
                "source": query_id[0],
                "best_rank": best_rank,
                "relevant": len(relevant_documents),
                "hits": {k: sum(1 for rank in ranks.values() if rank <= k) for k in cutoffs},
            }
        )

    relevant_documents = {key for documents in data.relevant.values() for key in documents}
    metrics = _aggregate(records, cutoffs)
    per_source_records: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        per_source_records.setdefault(record["source"], []).append(record)
    per_source: dict[str, Any] = {}
    for source in sorted(per_source_records):
        source_records = per_source_records[source]
        source_metrics = _aggregate(source_records, cutoffs)
        source_metrics["relevant_documents"] = float(
            len({key for record in source_records for key in data.relevant[record["query"]]})
        )
        source_metrics["candidate_documents"] = float(
            sum(1 for key in corpus_ids if key[0] == source)
        )
        per_source[source] = source_metrics

    documents_per_source: dict[str, int] = {}
    for source, _ in corpus_ids:
        documents_per_source[source] = documents_per_source.get(source, 0) + 1

    report: dict[str, Any] = {
        "generated_by": "lfm25_embedding_trainer.evaluation.evaluate_retrieval",
        "metric_definitions": dict(METRIC_DEFINITIONS),
        "dataset": {
            "pairs_path": str(pairs_path),
            "pair_rows": data.rows,
            "queries": len(data.queries),
            "relevant_pairs": sum(len(documents) for documents in data.relevant.values()),
            "relevant_documents": len(relevant_documents),
            "sources": len(per_source_records),
        },
        "candidate_corpus": {
            "path": str(corpus_path) if corpus_path is not None else None,
            "mode": corpus_mode if corpus_path is not None else "positives_only",
            "documents": len(corpus_ids),
            "pool_documents": pool_documents,
            "distractors": len(set(corpus_ids) - relevant_documents),
            "documents_per_source": dict(sorted(documents_per_source.items())),
        },
        "ks": cutoffs,
        "metrics": metrics,
        "per_source": per_source,
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def evaluate_reranker(
    scorer: RerankerScorer,
    pairs_path: Path,
    *,
    encoder: Encoder | None = None,
    top_k: int = 50,
    candidate_corpus: Path | None = None,
    corpus_mode: Literal["augment", "replace"] = "augment",
    batch_size: int = 16,
    device: str | None = None,
) -> dict[str, Any]:
    """Rank a candidate pool with a cross-encoder and report retrieval metrics.

    With an encoder, every query gets its dense top-k candidates plus all of its known
    positives. Without an encoder, every query is ranked over the full candidate pool
    (either ``candidate_corpus`` or the labeled positives from ``pairs_path``).
    ``device`` is accepted for callers that construct ``scorer`` and ``encoder``; this
    function does not move runtime models.
    """
    del device
    rows = list(read_jsonl(pairs_path))
    if not rows:
        raise ValueError("evaluation pair file is empty")
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    if top_k < 1:
        raise ValueError("top_k must be positive")
    if corpus_mode not in {"augment", "replace"}:
        raise ValueError("corpus_mode must be augment or replace")

    data = _load_pairs(rows)
    corpus, pool_documents = _build_corpus(
        data.documents, data.relevant, candidate_corpus, corpus_mode
    )
    corpus_ids = list(corpus)
    corpus_texts = list(corpus.values())
    corpus_index = {key: index for index, key in enumerate(corpus_ids)}
    query_ids = list(data.queries)

    candidate_keys: list[list[DocumentKey]] = []
    if encoder is not None:
        document_vectors = np.concatenate(
            [
                encoder.encode(corpus_texts[start : start + batch_size], prompt_name="document")
                for start in range(0, len(corpus_texts), batch_size)
            ]
        )
        query_vectors = np.concatenate(
            [
                encoder.encode(
                    [data.queries[query_id] for query_id in query_ids[start : start + batch_size]],
                    prompt_name="query",
                )
                for start in range(0, len(query_ids), batch_size)
            ]
        )
        for query_vector, query_id in zip(query_vectors, query_ids, strict=True):
            order = np.argsort(-(document_vectors @ query_vector), kind="stable")[:top_k]
            selected_indices = {int(index) for index in order}
            selected_indices.update(corpus_index[key] for key in data.relevant[query_id])
            candidate_keys.append([corpus_ids[index] for index in sorted(selected_indices)])
    else:
        candidate_keys = [list(corpus_ids) for _ in query_ids]

    pairs: list[tuple[str, str]] = []
    candidate_offsets: list[int] = []
    for query_id, candidates in zip(query_ids, candidate_keys, strict=True):
        candidate_offsets.append(len(pairs))
        query_text = data.queries[query_id]
        pairs.extend((query_text, corpus[key]) for key in candidates)

    scores: list[float] = []
    for start in range(0, len(pairs), batch_size):
        chunk = pairs[start : start + batch_size]
        chunk_scores = [float(score) for score in scorer.score_pairs(chunk)]
        if len(chunk_scores) != len(chunk):
            raise ValueError("scorer.score_pairs must return one score per pair")
        scores.extend(chunk_scores)

    cutoffs = (1, 5, 10)
    records: list[dict[str, Any]] = []
    for query_id, candidates, offset, candidate_count in zip(
        query_ids,
        candidate_keys,
        candidate_offsets,
        (len(keys) for keys in candidate_keys),
        strict=True,
    ):
        query_scores = np.asarray(scores[offset : offset + candidate_count], dtype=np.float64)
        order = np.argsort(-query_scores, kind="stable")
        inverse_order = np.empty_like(order)
        inverse_order[order] = np.arange(len(order))
        relevant_documents = data.relevant[query_id]
        candidate_index = {key: index for index, key in enumerate(candidates)}
        ranks = {key: int(inverse_order[candidate_index[key]]) + 1 for key in relevant_documents}
        records.append(
            {
                "query": query_id,
                "source": query_id[0],
                "best_rank": min(ranks.values()),
                "relevant": len(relevant_documents),
                "candidate_count": candidate_count,
                "hits": {k: sum(rank <= k for rank in ranks.values()) for k in cutoffs},
            }
        )

    metrics = _aggregate(records, cutoffs)
    per_source_records: dict[str, list[Mapping[str, Any]]] = {}
    for record in records:
        per_source_records.setdefault(record["source"], []).append(record)
    per_source: dict[str, Any] = {}
    for source in sorted(per_source_records):
        source_records = per_source_records[source]
        source_metrics = _aggregate(source_records, cutoffs)
        source_metrics["relevant_documents"] = float(
            len({key for record in source_records for key in data.relevant[record["query"]]})
        )
        source_metrics["candidate_documents"] = float(
            sum(1 for key in corpus_ids if key[0] == source)
        )
        source_metrics["scored_pairs"] = float(
            sum(int(record["candidate_count"]) for record in source_records)
        )
        per_source[source] = source_metrics

    documents_per_source: dict[str, int] = {}
    for source, _ in corpus_ids:
        documents_per_source[source] = documents_per_source.get(source, 0) + 1
    relevant_documents = {key for documents in data.relevant.values() for key in documents}

    return {
        "generated_by": "lfm25_embedding_trainer.evaluation.evaluate_reranker",
        "metric_definitions": dict(METRIC_DEFINITIONS),
        "dataset": {
            "pairs_path": str(pairs_path),
            "pair_rows": data.rows,
            "queries": len(data.queries),
            "relevant_pairs": sum(len(documents) for documents in data.relevant.values()),
            "relevant_documents": len(relevant_documents),
            "sources": len(per_source_records),
            "scorer": type(scorer).__name__,
        },
        "candidate_corpus": {
            "path": str(candidate_corpus) if candidate_corpus is not None else None,
            "mode": corpus_mode if candidate_corpus is not None else "positives_only",
            "documents": len(corpus_ids),
            "pool_documents": pool_documents,
            "distractors": len(set(corpus_ids) - relevant_documents),
            "documents_per_source": dict(sorted(documents_per_source.items())),
        },
        "retriever": {
            "provided": encoder is not None,
            "top_k": top_k if encoder is not None else None,
        },
        "ks": list(cutoffs),
        "metrics": metrics,
        "per_source": per_source,
        "num_candidates_per_query": _num_candidates_summary(
            [int(record["candidate_count"]) for record in records]
        ),
    }


def evaluate(model: Encoder, pairs_path: Path, batch_size: int = 32) -> dict[str, float]:
    """Score queries against the labeled positives and report best-rank metrics."""
    report = evaluate_retrieval(model, pairs_path, batch_size=batch_size, ks=(1, 5, 10))
    metrics = report["metrics"]
    return {
        name: float(metrics[name])
        for name in ("queries", "mrr", "recall_at_1", "recall_at_5", "recall_at_10")
    }


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, help="Hub model id or local checkpoint")
    parser.add_argument("--pairs", required=True, type=Path, help="labeled pairs JSONL")
    parser.add_argument(
        "--corpus",
        type=Path,
        default=None,
        help="candidate pool or corpus JSONL used as the ranking pool",
    )
    parser.add_argument(
        "--corpus-mode",
        choices=("augment", "replace"),
        default="augment",
        help="augment adds the pool to the positives, replace uses the pool as the corpus",
    )
    parser.add_argument("--output", required=True, type=Path, help="JSON artifact path")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--ks", default="1,5,10", help="comma-separated recall cutoffs")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--revision", default="main")
    args = parser.parse_args(argv)

    from .modeling import EmbeddingEncoder

    encoder = EmbeddingEncoder(args.model, revision=args.revision, device=args.device)
    cutoffs = tuple(int(part) for part in args.ks.split(",") if part.strip())
    report = evaluate_retrieval(
        encoder,
        args.pairs,
        corpus_path=args.corpus,
        corpus_mode=args.corpus_mode,
        batch_size=args.batch_size,
        ks=cutoffs,
        output_path=args.output,
    )
    print(json.dumps(report["metrics"], indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

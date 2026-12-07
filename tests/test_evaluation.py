import json
from pathlib import Path

import numpy as np
import pytest
from typer.testing import CliRunner

from lfm25_embedding_trainer.cli import app
from lfm25_embedding_trainer.evaluation import evaluate, evaluate_reranker


class FakeEncoder:
    vectors = {
        "document one": [1.0, 0.0],
        "document two": [0.0, 1.0],
        "document three": [-1.0, 0.0],
        "query one": [1.0, 0.0],
        "query two": [0.0, 1.0],
        "multi query": [0.0, 1.0],
    }

    def __init__(self) -> None:
        self.prompt_calls: list[str] = []

    def encode(
        self, texts: list[str], max_length: int = 512, prompt_name: str = "document"
    ) -> np.ndarray:
        self.prompt_calls.append(prompt_name)
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def test_evaluate_ranks_matching_documents_first(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    rows = [
        {"query": "query one", "positive": "document one", "source": "x", "source_id": "1"},
        {"query": "query two", "positive": "document two", "source": "x", "source_id": "2"},
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    encoder = FakeEncoder()
    metrics = evaluate(encoder, path, batch_size=1)
    assert metrics == {
        "queries": 2.0,
        "mrr": 1.0,
        "recall_at_1": 1.0,
        "recall_at_5": 1.0,
        "recall_at_10": 1.0,
    }
    assert encoder.prompt_calls == ["document", "document", "query", "query"]


def test_evaluate_rejects_empty_file(tmp_path: Path) -> None:
    path = tmp_path / "empty.jsonl"
    path.write_text("")
    with pytest.raises(ValueError, match="empty"):
        evaluate(FakeEncoder(), path)


def test_evaluate_groups_all_documents_for_one_query_as_relevant(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    rows = [
        {
            "query": "multi query",
            "query_id": "multi",
            "positive": "document one",
            "source": "x",
            "source_id": "1",
        },
        {
            "query": "multi query",
            "query_id": "multi",
            "positive": "document two",
            "source": "x",
            "source_id": "2",
        },
        {
            "query": "query one",
            "query_id": "other",
            "positive": "document three",
            "source": "x",
            "source_id": "3",
        },
    ]
    path.write_text("".join(json.dumps(row) + "\n" for row in rows))

    metrics = evaluate(FakeEncoder(), path)

    assert metrics["queries"] == 2.0
    assert metrics["recall_at_1"] == 0.5
    assert metrics["mrr"] == pytest.approx(2 / 3)


def _write_rerank_fixtures(tmp_path: Path) -> tuple[Path, Path]:
    rows = [
        {"query": "query one", "positive": "document one", "source": "x", "source_id": "1"},
        {"query": "query two", "positive": "document two", "source": "x", "source_id": "2"},
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    corpus_rows = [
        {"source": "x", "id": "1", "text": "document one"},
        {"source": "x", "id": "2", "text": "document two"},
        {"source": "x", "id": "3", "text": "document three"},
    ]
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_path.write_text("".join(json.dumps(row) + "\n" for row in corpus_rows))
    return pairs_path, corpus_path


class _PreferenceScorer:
    """Give the requested relevant document the highest score for each query."""

    def __init__(self, relevant: dict[str, float] | None = None) -> None:
        self.relevant = relevant or {}
        self.calls: list[list[tuple[str, str]]] = []

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        self.calls.append(list(pairs))
        return [1.0 if self.relevant.get(query) == document else -1.0 for query, document in pairs]


def test_evaluate_reranker_ranks_the_preferred_positive_first(tmp_path: Path) -> None:
    pairs_path, corpus_path = _write_rerank_fixtures(tmp_path)
    scorer = _PreferenceScorer({"query one": "document one", "query two": "document two"})

    report = evaluate_reranker(scorer, pairs_path, candidate_corpus=corpus_path)

    assert report["metrics"]["queries"] == 2.0
    assert report["metrics"]["mrr"] == 1.0
    assert report["metrics"]["recall_at_1"] == 1.0
    assert report["metrics"]["recall_at_5"] == 1.0
    assert report["metrics"]["recall_at_10"] == 1.0
    assert report["num_candidates_per_query"] == {
        "min": 3.0,
        "mean": 3.0,
        "median": 3.0,
        "max": 3.0,
        "total_scored_pairs": 6.0,
    }
    assert len(scorer.calls) == 1
    assert len(scorer.calls[0]) == 6


class _InvertedScorer:
    """Give every known positive the lowest score, reversing relevance order."""

    def __init__(self, relevant: dict[str, str]) -> None:
        self.relevant = relevant

    def score_pairs(self, pairs: list[tuple[str, str]]) -> list[float]:
        return [-1.0 if self.relevant.get(query) == document else 1.0 for query, document in pairs]


def test_evaluate_reranker_uses_best_rank_for_inverted_documents(tmp_path: Path) -> None:
    pairs_path, corpus_path = _write_rerank_fixtures(tmp_path)
    scorer = _InvertedScorer({"query one": "document one", "query two": "document two"})

    report = evaluate_reranker(scorer, pairs_path, candidate_corpus=corpus_path)

    assert report["metrics"]["mrr"] == pytest.approx(1 / 3)
    assert report["metrics"]["recall_at_1"] == 0.0
    assert report["metrics"]["recall_at_5"] == 1.0
    assert report["metrics"]["recall_at_10"] == 1.0


def test_evaluate_reranker_breaks_metrics_down_by_source(tmp_path: Path) -> None:
    pairs_path, corpus_path = _write_rerank_fixtures(tmp_path)
    scorer = _PreferenceScorer({"query one": "document one", "query two": "document two"})

    report = evaluate_reranker(scorer, pairs_path, candidate_corpus=corpus_path)

    assert set(report["per_source"]) == {"x"}
    source_metrics = report["per_source"]["x"]
    assert source_metrics["queries"] == 2.0
    assert source_metrics["mrr"] == 1.0
    assert source_metrics["recall_at_1"] == 1.0
    assert source_metrics["relevant_documents"] == 2.0
    assert source_metrics["candidate_documents"] == 3.0
    assert source_metrics["scored_pairs"] == 6.0


def test_cli_registers_and_routes_rerank_evaluation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pairs_path, corpus_path = _write_rerank_fixtures(tmp_path)
    output_path = tmp_path / "artifacts" / "rerank.json"

    class _StubCLIReranker(_PreferenceScorer):
        def __init__(self, model_id: str, device: str = "auto", batch_size: int = 16) -> None:
            super().__init__({"query one": "document one", "query two": "document two"})
            self.model_id = model_id
            self.device = device
            self.batch_size = batch_size

    monkeypatch.setattr("lfm25_embedding_trainer.reranker.Qwen3RerankerScorer", _StubCLIReranker)
    runner = CliRunner()
    result = runner.invoke(
        app,
        [
            "rerank-evaluate",
            "models/rerank",
            str(pairs_path),
            "--candidate-corpus",
            str(corpus_path),
            "--output",
            str(output_path),
        ],
    )

    assert result.exit_code == 0, result.output
    report = json.loads(output_path.read_text())
    assert report["generated_by"] == "lfm25_embedding_trainer.evaluation.evaluate_reranker"
    assert report["metrics"]["mrr"] == 1.0
    assert report["metrics"]["recall_at_1"] == 1.0


def test_evaluate_reranker_ranks_dense_top_k_augmented_with_positives(tmp_path: Path) -> None:
    rows = [
        {
            "query": "query one",
            "query_id": "q1",
            "positive": "document three",
            "source": "x",
            "source_id": "3",
        },
        {
            "query": "query two",
            "query_id": "q2",
            "positive": "document two",
            "source": "x",
            "source_id": "2",
        },
    ]
    pairs_path = tmp_path / "pairs.jsonl"
    pairs_path.write_text("".join(json.dumps(row) + "\n" for row in rows))
    corpus_path = tmp_path / "corpus.jsonl"
    corpus_rows = [
        {"source": "x", "id": "1", "text": "document one"},
        {"source": "x", "id": "2", "text": "document two"},
        {"source": "x", "id": "3", "text": "document three"},
    ]
    corpus_path.write_text("".join(json.dumps(row) + "\n" for row in corpus_rows))

    # FakeEncoder aligns query one ([1, 0]) with document one ([1, 0]) and puts document three
    # ([-1, 0]) last, so top_k=1 selects only [document one] before augmenting with positive
    # document three (2 candidates, skipping document two).
    scorer = _PreferenceScorer({"query one": "document three", "query two": "document two"})
    report = evaluate_reranker(
        scorer,
        pairs_path,
        encoder=FakeEncoder(),
        top_k=1,
        candidate_corpus=corpus_path,
    )

    assert report["retriever"] == {"provided": True, "top_k": 1}
    assert report["metrics"]["mrr"] == 1.0
    assert report["metrics"]["recall_at_1"] == 1.0
    assert report["num_candidates_per_query"] == {
        "min": 1.0,
        "mean": 1.5,
        "median": 1.5,
        "max": 2.0,
        "total_scored_pairs": 3.0,
    }

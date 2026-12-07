from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

try:
    from lfm25_embedding_trainer.evaluation import evaluate_retrieval
    from lfm25_embedding_trainer.splitting import plan_split, split_pairs
except ModuleNotFoundError:  # pragma: no cover - source checkout without an install
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from lfm25_embedding_trainer.evaluation import evaluate_retrieval
    from lfm25_embedding_trainer.splitting import plan_split, split_pairs

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = REPO_ROOT / "scripts" / "make_split.py"
PARTITIONS = ("train", "dev", "test")


def _rows() -> list[dict[str, object]]:
    """Rows that contain every leak vector the splitter has to close."""
    return [
        # document a1 appears under two groups, which forces those groups together
        {
            "query": "query one",
            "query_id": "query-one",
            "positive": "document a",
            "source": "catalog",
            "source_id": "a1",
            "group_id": "group-one",
        },
        {
            "query": "query two",
            "query_id": "query-two",
            "positive": "document a",
            "source": "catalog",
            "source_id": "a1",
            "group_id": "group-two",
        },
        # the same query holds two relevant documents
        {
            "query": "query three",
            "query_id": "query-three",
            "positive": "document b",
            "source": "catalog",
            "source_id": "b1",
            "group_id": "group-three",
        },
        {
            "query": "query three",
            "query_id": "query-three",
            "positive": "document c",
            "source": "catalog",
            "source_id": "c1",
            "group_id": "group-four",
        },
        {
            "query": "query four",
            "query_id": "query-four",
            "positive": "document d",
            "source": "manuals",
            "source_id": "d1",
            "group_id": "group-five",
        },
        {
            "query": "query five",
            "query_id": "query-five",
            "positive": "document e",
            "source": "manuals",
            "source_id": "e1",
            "group_id": "group-six",
        },
    ]


def _write_pairs(path: Path, rows: list[dict[str, object]]) -> Path:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return path


def _identities(path: Path) -> dict[str, set[tuple[str, str]]]:
    rows = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]
    documents = {(str(row["source"]), str(row["source_id"])) for row in rows}
    queries = {(str(row["source"]), str(row.get("query_id") or row["query"])) for row in rows}
    groups = {(str(row["source"]), str(row.get("group_id") or row["source_id"])) for row in rows}
    return {"documents": documents, "queries": queries, "groups": groups}


def test_partitions_have_zero_document_overlap(tmp_path: Path) -> None:
    source = _write_pairs(tmp_path / "pairs.jsonl", _rows())
    output = tmp_path / "splits"

    counts = split_pairs(source, output, dev_ratio=0.2, test_ratio=0.2)

    assert sum(counts.values()) == len(_rows())
    identities = {partition: _identities(output / f"{partition}.jsonl") for partition in PARTITIONS}
    for left in PARTITIONS:
        for right in PARTITIONS:
            if left == right:
                continue
            for kind in ("documents", "queries", "groups"):
                assert identities[left][kind] & identities[right][kind] == set()


def test_document_spanning_two_groups_is_not_split(tmp_path: Path) -> None:
    rows = _rows()
    source = _write_pairs(tmp_path / "pairs.jsonl", rows)
    output = tmp_path / "splits"

    plan = plan_split(rows, train_ratio=0.8, dev_ratio=0.1, test_ratio=0.1)
    split_pairs(source, output, dev_ratio=0.1, test_ratio=0.1)

    placements = {
        row["query_id"]: partition
        for partition in PARTITIONS
        for row in [
            json.loads(line)
            for line in (output / f"{partition}.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        ]
    }
    assert placements["query-one"] == placements["query-two"]
    conflicting = [
        conflict for conflict in plan.conflicts if conflict.document == ("catalog", "a1")
    ]
    assert len(conflicting) == 1
    assert conflicting[0].groups == ("group-one", "group-two")
    assert conflicting[0].forced_merge is True


def test_split_is_deterministic_across_two_runs(tmp_path: Path) -> None:
    source = _write_pairs(tmp_path / "pairs.jsonl", _rows())
    first = tmp_path / "first"
    second = tmp_path / "second"

    first_counts = split_pairs(source, first, dev_ratio=0.2, test_ratio=0.2)
    second_counts = split_pairs(source, second, dev_ratio=0.2, test_ratio=0.2)

    assert first_counts == second_counts
    for partition in PARTITIONS:
        assert (first / f"{partition}.jsonl").read_bytes() == (
            second / f"{partition}.jsonl"
        ).read_bytes()


def test_missing_document_identity_is_rejected(tmp_path: Path) -> None:
    rows = _rows()
    rows[0].pop("source_id")
    source = _write_pairs(tmp_path / "pairs.jsonl", rows)
    output = tmp_path / "splits"

    with pytest.raises(ValueError, match="source ID"):
        split_pairs(source, output, dev_ratio=0.2, test_ratio=0.2)

    assert not list(output.glob("*.jsonl"))


def test_contradictory_document_identity_is_rejected(tmp_path: Path) -> None:
    rows = _rows()
    rows[1]["positive"] = "a different text for the same document identity"
    source = _write_pairs(tmp_path / "pairs.jsonl", rows)
    output = tmp_path / "splits"

    with pytest.raises(ValueError, match="multiple texts"):
        split_pairs(source, output, dev_ratio=0.2, test_ratio=0.2)

    assert not list(output.glob("*.jsonl"))


def _run_script(input_path: Path, output_directory: Path) -> subprocess.CompletedProcess:
    environment = os.environ.copy()
    environment["PYTHONPATH"] = os.pathsep.join(
        [str(REPO_ROOT / "src"), environment.get("PYTHONPATH", "")]
    ).strip(os.pathsep)
    return subprocess.run(
        [
            sys.executable,
            str(SCRIPT),
            "--input",
            str(input_path),
            "--output-dir",
            str(output_directory),
            "--fractions",
            "0.8",
            "0.1",
            "0.1",
        ],
        capture_output=True,
        text=True,
        env=environment,
        check=False,
    )


def test_script_writes_manifest_with_zero_overlap_and_hashes(tmp_path: Path) -> None:
    source = _write_pairs(tmp_path / "pairs.jsonl", _rows())
    output = tmp_path / "splits"

    result = _run_script(source, output)

    assert result.returncode == 0, result.stderr
    manifest = json.loads((output / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["overlap"]["zero_document_overlap"] is True
    assert manifest["overlap"]["passed"] is True
    assert manifest["seed"] == 0
    assert manifest["fractions"] == {"train": 0.8, "dev": 0.1, "test": 0.1}
    assert manifest["split_rule"]["version"] >= 2
    for partition in PARTITIONS:
        summary = manifest["partitions"][partition]
        assert summary["rows"] == sum(
            1
            for line in (output / f"{partition}.jsonl").read_text(encoding="utf-8").splitlines()
            if line
        )
        assert summary["unique_documents"] <= summary["rows"]
        assert len(summary["sha256"]) == 64


def test_script_rejects_a_leaky_input(tmp_path: Path) -> None:
    rows = _rows()
    rows[0].pop("source_id")
    source = _write_pairs(tmp_path / "pairs.jsonl", rows)
    output = tmp_path / "splits"

    result = _run_script(source, output)

    assert result.returncode != 0
    assert "make_split failed" in result.stderr
    assert not (output / "manifest.json").exists()


class FakeEncoder:
    """Deterministic two dimensional encoder with a known ranking."""

    vectors = {
        "document one": [1.0, 0.0],
        "document two": [0.6, 0.8],
        "document three": [0.0, 1.0],
        "document four": [0.8, 0.6],
        "distractor one": [-1.0, 0.0],
        "distractor two": [0.0, -1.0],
        "query one": [1.0, 0.0],
        "query two": [0.0, 1.0],
        "query three": [0.0, 1.0],
    }

    def encode(self, texts: list[str], max_length: int = 512, prompt_name: str = "document"):
        return np.asarray([self.vectors[text] for text in texts], dtype=np.float32)


def _retrieval_rows() -> list[dict[str, object]]:
    return [
        {
            "query": "query one",
            "query_id": "q1",
            "positive": "document one",
            "source": "catalog",
            "source_id": "d1",
        },
        {
            "query": "query one",
            "query_id": "q1",
            "positive": "document two",
            "source": "catalog",
            "source_id": "d2",
        },
        {
            "query": "query two",
            "query_id": "q2",
            "positive": "document three",
            "source": "catalog",
            "source_id": "d3",
        },
        {
            "query": "query three",
            "query_id": "q3",
            "positive": "document four",
            "source": "manuals",
            "source_id": "d4",
        },
    ]


def _retrieval_corpus_rows() -> list[dict[str, object]]:
    return [
        {"source": "catalog", "source_id": "d1", "text": "document one"},
        {"source": "catalog", "source_id": "d2", "text": "document two"},
        {"source": "catalog", "source_id": "d3", "text": "document three"},
        {"source": "manuals", "source_id": "d4", "text": "document four"},
        {"source": "catalog", "source_id": "d5", "text": "distractor one"},
        {"source": "catalog", "source_id": "d6", "text": "distractor two"},
    ]


def test_retrieval_scores_against_a_candidate_pool(tmp_path: Path) -> None:
    pairs = _write_pairs(tmp_path / "pairs.jsonl", _retrieval_rows())
    corpus = _write_pairs(tmp_path / "corpus.jsonl", _retrieval_corpus_rows())
    artifact = tmp_path / "evaluation.json"

    report = evaluate_retrieval(
        FakeEncoder(),
        pairs,
        corpus_path=corpus,
        batch_size=2,
        output_path=artifact,
    )

    metrics = report["metrics"]
    assert metrics["queries"] == 3.0
    assert metrics["mrr"] == pytest.approx((1.0 + 1.0 + 1.0 / 3.0) / 3.0)
    assert metrics["recall_at_1"] == pytest.approx(2.0 / 3.0)
    assert metrics["multi_positive_recall_at_1"] == pytest.approx((0.5 + 1.0 + 0.0) / 3.0)
    assert metrics["multi_positive_recall_at_5"] == pytest.approx(1.0)
    assert report["candidate_corpus"]["documents"] == 6
    assert report["candidate_corpus"]["distractors"] == 2
    assert report["candidate_corpus"]["mode"] == "augment"

    per_source = report["per_source"]
    assert set(per_source) == {"catalog", "manuals"}
    assert per_source["catalog"]["queries"] == 2.0
    assert per_source["catalog"]["mrr"] == pytest.approx(1.0)
    assert per_source["catalog"]["multi_positive_recall_at_1"] == pytest.approx(0.75)
    assert per_source["manuals"]["queries"] == 1.0
    assert per_source["manuals"]["mrr"] == pytest.approx(1.0 / 3.0)
    assert per_source["manuals"]["multi_positive_recall_at_1"] == pytest.approx(0.0)

    written = json.loads(artifact.read_text(encoding="utf-8"))
    assert written == report
    definitions = written["metric_definitions"]
    assert "multi_positive_recall_at_k" in definitions
    assert "best-rank MRR" in definitions["mrr"]
    assert (
        "fraction of that query's relevant documents" in definitions["multi_positive_recall_at_k"]
    )


def test_retrieval_rejects_a_corpus_that_is_missing_relevant_documents(tmp_path: Path) -> None:
    pairs = _write_pairs(tmp_path / "pairs.jsonl", _retrieval_rows())
    corpus = _write_pairs(
        tmp_path / "corpus.jsonl",
        [row for row in _retrieval_corpus_rows() if row["source_id"] != "d2"],
    )

    with pytest.raises(ValueError, match="missing 1 relevant documents"):
        evaluate_retrieval(FakeEncoder(), pairs, corpus_path=corpus, corpus_mode="replace")

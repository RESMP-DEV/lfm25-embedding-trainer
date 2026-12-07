"""Offline, torch-free tests for scripts/mine_negatives_dense.py."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "mine_negatives_dense.py"


def load_miner() -> ModuleType:
    """Import the mining script by path, matching this repository's script tests."""
    spec = importlib.util.spec_from_file_location("mine_negatives_dense_under_test", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


mod = load_miner()


class FakeEncoder:
    """Deterministic stand-in for EmbeddingEncoder backed by a text -> vector map."""

    def __init__(self, vectors: dict[str, list[float]]) -> None:
        self.vectors = {key: np.asarray(vec, dtype=np.float32) for key, vec in vectors.items()}
        self.calls: list[tuple[str, list[str]]] = []

    def encode(self, texts: list[str], *, prompt_name: str) -> np.ndarray:
        self.calls.append((prompt_name, list(texts)))
        dim = next(iter(self.vectors.values())).shape[0]
        rows = [self.vectors.get(text, np.zeros(dim, dtype=np.float32)) for text in texts]
        return np.stack(rows).astype(np.float32)


def _row(
    query: str,
    positive: str,
    source: str,
    source_id: str,
    **extra: Any,
) -> dict[str, Any]:
    row: dict[str, Any] = {
        "query": query,
        "positive": positive,
        "source": source,
        "source_id": source_id,
    }
    row.update(extra)
    return row


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> str:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    return str(path)


# Exclusion fixture. The corpus is keyed by (source, source_id), so "Alpha doc"
# appears twice under two keys: a query excludes one by identity and the other
# by normalized text equality.
EXCLUSION_VECTORS = {
    "q1": [1.0, 0.0, 0.0],
    "q2": [0.0, 1.0, 0.0],
    "q3": [0.0, 0.0, 1.0],
    "q4": [1.0, 1.0, 1.0],
    "Alpha doc": [1.0, 0.0, 0.0],
    "Beta  doc": [0.9, 0.1, 0.0],
    "Gamma doc": [0.5, 0.5, 0.0],
}
EXCLUSION_ROWS = [
    _row("q1", "Alpha doc", "s", "0"),
    _row("q2", "Beta  doc", "s", "1"),
    _row("q3", "Gamma doc", "s", "2"),
    _row("q4", "Alpha doc", "s", "3"),
]

# Ordering fixture with four distinct documents.
ORDER_VECTORS = {
    "q1": [1.0, 0.0, 0.0],
    "q2": [0.0, 1.0, 0.0],
    "q3": [0.0, 0.0, 1.0],
    "q4": [1.0, 1.0, 1.0],
    "Doc A": [1.0, 0.0, 0.0],
    "Doc B": [0.9, 0.1, 0.0],
    "Doc C": [0.5, 0.5, 0.0],
    "Doc D": [0.2, 0.2, 0.6],
}
ORDER_ROWS = [
    _row("q1", "Doc A", "s", "0"),
    _row("q2", "Doc B", "s", "1"),
    _row("q3", "Doc C", "s", "2"),
    _row("q4", "Doc D", "s", "3"),
]


def _normalized_scores(query: str, vectors: dict[str, list[float]]) -> dict[str, float]:
    """Cosine-style scores of one query against every document of the fixture."""
    query_vec = np.asarray(vectors[query], dtype=np.float32)
    query_vec = query_vec / np.linalg.norm(query_vec)
    scores: dict[str, float] = {}
    for text, vector in vectors.items():
        if text.startswith("q") and text not in ("q1", "q2", "q3", "q4"):
            continue
        doc_vec = np.asarray(vector, dtype=np.float32)
        doc_vec = doc_vec / np.linalg.norm(doc_vec)
        scores[text] = float(query_vec @ doc_vec)
    return scores


def test_positives_excluded_by_identity_and_normalized_text() -> None:
    encoder = FakeEncoder(EXCLUSION_VECTORS)

    out, stats = mod.mine_negatives(EXCLUSION_ROWS, encoder, np=np, k=10, n=5)

    first = [neg["text"] for neg in out[0]["negatives"]]
    assert "Alpha doc" not in first
    second = [neg["text"] for neg in out[1]["negatives"]]
    assert "Beta  doc" not in second
    third = [neg["text"] for neg in out[2]["negatives"]]
    assert "Gamma doc" not in third
    fourth = [neg["text"] for neg in out[3]["negatives"]]
    assert "Alpha doc" not in fourth

    assert stats["excluded_identity"] == 4
    assert stats["excluded_text"] == 2
    assert stats["queries"] == 4
    # Two queries keep three candidates, two queries keep two: the own
    # positive is dropped by identity and its duplicate by normalized text.
    assert stats["negatives"] == 10


def test_hardest_first_order_matches_fake_scores() -> None:
    encoder = FakeEncoder(ORDER_VECTORS)

    out, _ = mod.mine_negatives(ORDER_ROWS, encoder, np=np, k=10, n=3)

    negatives = out[0]["negatives"]
    texts = [neg["text"] for neg in negatives]
    scores = _normalized_scores("q1", ORDER_VECTORS)
    expected = sorted(
        (text for text in texts),
        key=lambda text: scores[text],
        reverse=True,
    )
    assert texts == expected
    assert texts == ["Doc B", "Doc C", "Doc D"]

    observed = [scores[text] for text in texts]
    assert observed == sorted(observed, reverse=True)


def test_corpus_dedupe_keeps_first_positive_per_key() -> None:
    rows = [
        _row("q1", "Alpha doc", "s", "0"),
        _row("q2", "Alpha doc REPLACED", "s", "0"),
        _row("q3", "Beta  doc", "s", "1"),
    ]

    texts, keys = mod.build_corpus(rows)

    assert texts == ["Alpha doc", "Beta  doc"]
    assert keys == [("s", "0"), ("s", "1")]


def test_output_preserves_input_fields_and_adds_canonical_negatives() -> None:
    row = _row("q1", "Doc A", "s", "0", query_id="row-1", group_id="g-7")
    encoder = FakeEncoder(ORDER_VECTORS)

    out, _ = mod.mine_negatives([row, *ORDER_ROWS[1:]], encoder, np=np, k=10, n=2)

    produced = out[0]
    for key, value in row.items():
        assert produced[key] == value
    assert set(produced) == set(row) | {"negatives"}
    for negative in produced["negatives"]:
        assert set(negative) == {"source", "source_id", "text"}
    assert produced["negatives"][0]["source"] == "s"
    assert produced["negatives"][0]["source_id"] == "1"
    assert produced["negatives"][0]["text"] == "Doc B"


def test_limit_truncates_and_dry_run_writes_nothing(
    tmp_path: Path, monkeypatch: Any, capsys: Any
) -> None:
    rows = [
        _row("q1", "Doc A", "s", "0"),
        _row("q2", "Doc B", "s", "1"),
        _row("q3", "Doc C", "s", "2"),
        _row("q4", "Doc D", "s", "3"),
    ]
    input_path = _write_jsonl(tmp_path / "input.jsonl", rows)
    output_path = tmp_path / "out.jsonl"
    monkeypatch.setattr(mod, "_load_encoder", lambda model_path, device: FakeEncoder(ORDER_VECTORS))

    exit_code = mod.main(
        [
            "--input",
            input_path,
            "--output",
            str(output_path),
            "--model",
            "/nonexistent/model",
            "--device",
            "cpu",
            "--limit",
            "2",
            "--dry-run",
        ]
    )
    captured = capsys.readouterr()
    assert exit_code == 0
    assert not output_path.exists()
    assert "corpus_size=2" in captured.out
    assert "positives_count=2" in captured.out
    assert "source_id=" in captured.out
    assert "score=" in captured.out

    exit_code = mod.main(
        [
            "--input",
            input_path,
            "--output",
            str(output_path),
            "--model",
            "/nonexistent/model",
            "--device",
            "cpu",
            "--limit",
            "2",
        ]
    )
    assert exit_code == 0
    written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert len(written) == 2
    assert all("negatives" in row for row in written)


def test_exclude_positives_from_partition(tmp_path: Path, monkeypatch: Any) -> None:
    rows = [
        _row("q1", "Doc A", "s", "0"),
        _row("q2", "Doc B", "s", "1"),
        _row("q3", "Doc C", "s", "2"),
    ]
    input_path = _write_jsonl(tmp_path / "input.jsonl", rows)
    exclude_path = _write_jsonl(
        tmp_path / "dev.jsonl",
        [_row("dev query", "Doc C", "s", "2")],
    )
    output_path = tmp_path / "out.jsonl"
    monkeypatch.setattr(mod, "_load_encoder", lambda model_path, device: FakeEncoder(ORDER_VECTORS))

    exit_code = mod.main(
        [
            "--input",
            input_path,
            "--output",
            str(output_path),
            "--model",
            "/nonexistent/model",
            "--device",
            "cpu",
            "--exclude-positives-from",
            exclude_path,
        ]
    )

    assert exit_code == 0
    written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    assert len(written) == 3
    for row in written:
        assert all(neg["source_id"] != "2" for neg in row["negatives"])
        assert all(neg["text"] != "Doc C" for neg in row["negatives"])


def test_negative_scope_loose_keeps_text_duplicates(tmp_path: Path, monkeypatch: Any) -> None:
    rows = [
        _row("q1", "Alpha doc", "s", "0"),
        _row("q2", "Beta  doc", "s", "1"),
        _row("q3", "Alpha doc", "s", "2"),
    ]
    input_path = _write_jsonl(tmp_path / "input.jsonl", rows)
    output_path = tmp_path / "out.jsonl"
    monkeypatch.setattr(
        mod, "_load_encoder", lambda model_path, device: FakeEncoder(EXCLUSION_VECTORS)
    )

    exit_code = mod.main(
        [
            "--input",
            input_path,
            "--output",
            str(output_path),
            "--model",
            "/nonexistent/model",
            "--device",
            "cpu",
            "--negative-scope",
            "loose",
        ]
    )

    assert exit_code == 0
    written = [json.loads(line) for line in output_path.read_text(encoding="utf-8").splitlines()]
    first = [neg["text"] for neg in written[0]["negatives"]]
    assert "Alpha doc" in first

from __future__ import annotations

import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lfm25_embedding_trainer.data import validate_pairs

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "mine_negatives.py"

TEMPLATES = [
    ("reset the device", "Hold the reset button for ten seconds.", "reset"),
    ("install the client", "Run the installer to add the desktop client.", "install"),
    ("update the firmware", "Flash the firmware image onto the board.", "firmware"),
    ("rotate the api key", "Create a new key and revoke the old one.", "keys"),
    ("check the service logs", "Open the service log and read the error line.", "logs"),
]


def load_miner() -> ModuleType:
    """Import the miner script by path so the tests never need the console entry point."""
    spec = importlib.util.spec_from_file_location("mine_negatives_under_test", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def build_rows(count: int = 3) -> list[dict[str, Any]]:
    """Build pair rows in the trainer's schema."""
    return [
        {"query": query, "positive": positive, "source": "manual", "source_id": source_id}
        for query, positive, source_id in TEMPLATES[:count]
    ]


def build_corpus(miner: ModuleType, rows: list[dict[str, Any]]) -> list[dict[str, str]]:
    """Build the stub corpus from the known positives."""
    return [
        miner.make_document_reference(row["source"], row["source_id"], row["positive"])
        for row in rows
    ]


def test_miner_excludes_known_positives() -> None:
    miner = load_miner()
    rows = build_rows(3)
    searcher = miner.StubSearchClient(
        build_corpus(miner, rows),
        collection="manual",
        filler_count=32,
    )
    augmented, summary = miner.mine_pairs(
        rows,
        embedder=miner.StubEmbeddingClient(),
        searcher=searcher,
        config=miner.MinerConfig(),
        k=2,
        n=10,
        collection="manual",
    )
    positive_identities = {(row["source"], row["source_id"]) for row in rows}
    positive_texts = {row["positive"] for row in rows}
    assert len(augmented) == 3
    for row in augmented:
        identities = {(item["source"], item["source_id"]) for item in row["negatives"]}
        texts = {item["text"] for item in row["negatives"]}
        assert identities.isdisjoint(positive_identities)
        assert texts.isdisjoint(positive_texts)
        assert all(item["source_id"].startswith("stub-negative-") for item in row["negatives"])
    assert summary["excluded_identity"] == len(rows) * len(rows)
    assert summary["excluded_text"] == 0


def test_miner_excludes_positives_of_other_partitions() -> None:
    miner = load_miner()
    rows = build_rows(3)
    other_partition = [
        {
            "query": "unrelated query",
            "positive": "A document that lives in another partition.",
            "source": "manual",
            "source_id": "other-partition",
        }
    ]
    searcher = miner.StubSearchClient(
        build_corpus(miner, rows)
        + [
            miner.make_document_reference(
                other_partition[0]["source"],
                other_partition[0]["source_id"],
                other_partition[0]["positive"],
            )
        ],
        collection="manual",
        filler_count=32,
    )
    augmented, summary = miner.mine_pairs(
        rows,
        embedder=miner.StubEmbeddingClient(),
        searcher=searcher,
        config=miner.MinerConfig(),
        k=2,
        n=10,
        collection="manual",
        extra_positive_documents=[
            miner.make_document_reference(
                other_partition[0]["source"],
                other_partition[0]["source_id"],
                other_partition[0]["positive"],
            )
        ],
    )
    for row in augmented:
        identities = {(item["source"], item["source_id"]) for item in row["negatives"]}
        assert ("manual", "other-partition") not in identities
    assert summary["excluded_identity"] == len(rows) * (len(rows) + 1)


@pytest.mark.parametrize("k", [1, 2, 3])
def test_miner_respects_the_k_limit(k: int) -> None:
    miner = load_miner()
    rows = build_rows(3)
    searcher = miner.StubSearchClient(
        build_corpus(miner, rows),
        collection="manual",
        filler_count=32,
    )
    augmented, summary = miner.mine_pairs(
        rows,
        embedder=miner.StubEmbeddingClient(),
        searcher=searcher,
        config=miner.MinerConfig(),
        k=k,
        n=10,
        collection="manual",
    )
    assert all(len(row["negatives"]) == k for row in augmented)
    assert summary["rows_with_k_negatives"] == len(rows)
    assert summary["rows_short_of_k"] == 0
    assert summary["negatives"] == k * len(rows)


def test_miner_reports_rows_short_of_k_when_the_pool_is_exhausted() -> None:
    miner = load_miner()
    rows = build_rows(3)
    searcher = miner.StubSearchClient(
        build_corpus(miner, rows),
        collection="manual",
        filler_count=1,
    )
    augmented, summary = miner.mine_pairs(
        rows,
        embedder=miner.StubEmbeddingClient(),
        searcher=searcher,
        config=miner.MinerConfig(),
        k=3,
        n=5,
        collection="manual",
    )
    assert all(len(row["negatives"]) == 1 for row in augmented)
    assert summary["rows_short_of_k"] == len(rows)


def test_miner_rejects_a_candidate_pool_smaller_than_k() -> None:
    miner = load_miner()
    rows = build_rows(2)
    with pytest.raises(ValueError, match="n must be at least k"):
        miner.mine_pairs(
            rows,
            embedder=miner.StubEmbeddingClient(),
            searcher=miner.StubSearchClient([], collection="manual"),
            config=miner.MinerConfig(),
            k=4,
            n=2,
            collection="manual",
        )


def test_dry_run_writes_well_formed_output_without_touching_the_network(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    miner = load_miner()

    def forbidden(*args: object, **kwargs: object) -> None:
        raise AssertionError("the dry run must not touch the network")

    monkeypatch.setattr(urllib.request, "urlopen", forbidden)
    rows = build_rows(5)
    fixture = tmp_path / "pairs.jsonl"
    fixture.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")
    output = tmp_path / "mined.jsonl"

    assert miner.main([str(fixture), str(output), "--k", "3", "--n", "8", "--dry-run"]) == 0

    mined = [json.loads(line) for line in output.read_text(encoding="utf-8").splitlines()]
    assert len(mined) == 5
    positive_identities = {(row["source"], row["source_id"]) for row in rows}
    positive_texts = {row["positive"] for row in rows}
    for row in mined:
        assert len(row["negatives"]) == 3
        identities = {(item["source"], item["source_id"]) for item in row["negatives"]}
        texts = {item["text"] for item in row["negatives"]}
        assert identities.isdisjoint(positive_identities)
        assert texts.isdisjoint(positive_texts)
    assert validate_pairs(output) == {
        "pairs": 5,
        "unique_documents": 5,
        "unique_groups": 5,
        "sources": {"manual": 5},
    }


def test_validate_pairs_rejects_a_negative_that_repeats_the_positive(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        json.dumps(
            {
                "query": "reset the device",
                "positive": "Hold the reset button for ten seconds.",
                "source": "manual",
                "source_id": "reset",
                "negatives": [
                    {
                        "source": "manual",
                        "source_id": "reset",
                        "text": "Hold the reset button for ten seconds.",
                    }
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="repeats the positive document"):
        validate_pairs(path)


def test_validate_pairs_accepts_mined_negatives(tmp_path: Path) -> None:
    path = tmp_path / "pairs.jsonl"
    path.write_text(
        json.dumps(
            {
                "query": "reset the device",
                "positive": "Hold the reset button for ten seconds.",
                "source": "manual",
                "source_id": "reset",
                "negatives": [
                    {"source": "manual", "source_id": "other", "text": "A different document."}
                ],
            }
        )
        + "\n",
        encoding="utf-8",
    )
    assert validate_pairs(path) == {
        "pairs": 1,
        "unique_documents": 1,
        "unique_groups": 1,
        "sources": {"manual": 1},
    }


def test_parse_search_hits_parses_the_live_response_shape() -> None:
    miner = load_miner()
    payload = {
        "code": 0,
        "data": [
            {
                "id": "2825133976664797738",
                "distance": "0.47279435",
                "content": '  },\n  "state_paths": []\n}',
                "metadata": {"relative_path": "manifests/cua.tool.json"},
            }
        ],
    }
    assert miner.parse_search_hits(payload) == [
        miner.SearchHit(
            id="2825133976664797738",
            score=0.47279435,
            text='  },\n  "state_paths": []\n}',
            metadata={"relative_path": "manifests/cua.tool.json"},
        )
    ]


def test_http_clients_send_the_live_request_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    miner = load_miner()
    calls: list[tuple[str, dict[str, Any]]] = []

    class FakeResponse:
        def __init__(self, payload: dict[str, Any]) -> None:
            self._body = json.dumps(payload).encode("utf-8")

        def read(self) -> bytes:
            return self._body

        def __enter__(self) -> FakeResponse:
            return self

        def __exit__(self, *args: object) -> bool:
            return False

    def fake_urlopen(request: Any, timeout: float | None = None) -> FakeResponse:
        calls.append((request.full_url, json.loads(request.data.decode("utf-8"))))
        if request.full_url.endswith("/embeddings"):
            return FakeResponse({"data": [{"embedding": [0.1, 0.2, 0.3]}]})
        return FakeResponse({"code": 0, "data": [{"id": "7", "distance": 0.5, "content": "chunk"}]})

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    config = miner.MinerConfig(embedding_dimension=3)

    assert miner.HttpEmbeddingClient(config).embed(["hello"]) == [[0.1, 0.2, 0.3]]
    assert calls[-1] == (
        f"{config.embedding_url}/embeddings",
        {"model": config.embedding_model, "input": ["hello"]},
    )

    hits = miner.MilvusRestClient(config).search("toolbelt_abc", [0.1, 0.2, 0.3], 5)
    assert hits[0].id == "7"
    url, payload = calls[-1]
    assert url == f"{config.milvus_url}/v2/vectordb/entities/search"
    assert payload["collectionName"] == "toolbelt_abc"
    assert payload["annsField"] == "vector"
    assert payload["limit"] == 5
    assert payload["outputFields"] == ["id", "content", "metadata"]

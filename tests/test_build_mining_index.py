from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
import urllib.request
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_mining_index.py"


def load_builder() -> ModuleType:
    """Import the builder script by path, matching this repository's script tests."""
    spec = importlib.util.spec_from_file_location("build_mining_index_under_test", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_pairs(path: Path, rows: list[dict[str, Any]]) -> None:
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def row(source: str, source_id: str, positive: str) -> dict[str, Any]:
    return {
        "query": f"query for {source_id}",
        "positive": positive,
        "source": source,
        "source_id": source_id,
    }


def forbidden_urlopen(*args: object, **kwargs: object) -> None:
    raise AssertionError("urlopen must not be called by this offline test")


class FakeEmbedder:
    def __init__(self, dimension: int = 3) -> None:
        self.dimension = dimension
        self.calls: list[list[str]] = []

    def embed(self, texts: list[str]) -> list[list[float]]:
        self.calls.append(list(texts))
        return [[float(len(text)), 0.0, 1.0] for text in texts]


class FakeMilvus:
    def __init__(self, *, exists: bool = False) -> None:
        self.exists = exists
        self.calls: list[tuple[str, dict[str, Any]]] = []
        self.entities: list[dict[str, Any]] = []

    def prepare(self, collection: str, *, recreate: bool) -> bool:
        existed = self.exists
        if existed and not recreate:
            raise RuntimeError(f"collection {collection!r} already exists")
        self.calls.append(("prepare", {"collection": collection, "recreate": recreate}))
        self.exists = False
        return recreate and existed

    @staticmethod
    def entity(document: Any, vector: list[float]) -> dict[str, Any]:
        return {
            "id": hashlib.sha256(f"{document.source}\0{document.source_id}".encode()).hexdigest(),
            "content": document.content,
            "metadata": {"source": document.source, "source_id": document.source_id},
            "vector": vector,
        }

    def insert(self, collection: str, entities: list[dict[str, Any]]) -> int:
        self.calls.append(("insert", {"collection": collection, "count": len(entities)}))
        self.entities.extend(entities)
        return len(entities)


def test_dedupe_keeps_the_first_identity(tmp_path: Path) -> None:
    builder = load_builder()
    first = row("docs", "doc-1", "first positive")
    duplicate = row("docs", "doc-1", "duplicate positive")
    unique = row("docs", "doc-2", "second positive")
    fixture = tmp_path / "pairs.jsonl"
    write_pairs(fixture, [first, duplicate, unique])

    documents = list(builder.iter_unique_documents([fixture]))
    counts = builder.count_unique_documents([fixture], first_rows=2)

    assert documents == [
        builder.IndexDocument("docs", "doc-1", "first positive"),
        builder.IndexDocument("docs", "doc-2", "second positive"),
    ]
    assert (counts.rows, counts.documents, counts.duplicates) == (3, 2, 1)
    assert counts.first_rows is not None
    assert [entry.content for entry in counts.first_rows] == ["first positive", "second positive"]


def test_non_numeric_dimension_fails_loudly() -> None:
    builder = load_builder()
    parser = builder.build_parser()
    with pytest.raises(SystemExit, match="2"):
        parser.parse_args(["--collection", "mix-v2", "--embedding-dimension", "not-an-int"])
    with pytest.raises(ValueError, match="EMBEDDING_DIMENSION must be an integer"):
        builder._resolved_dimension("not-an-int")


def test_dry_run_prints_counts_without_http(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    builder = load_builder()
    monkeypatch.setattr(urllib.request, "urlopen", forbidden_urlopen)
    fixture = tmp_path / "pairs.jsonl"
    write_pairs(
        fixture,
        [
            row("docs", "doc-1", "first"),
            row("docs", "doc-1", "duplicate"),
            row("docs", "doc-2", "second"),
        ],
    )

    exit_code = builder.main(
        [
            "--input",
            str(fixture),
            "--collection",
            "unused-collection",
            "--dry-run",
        ]
    )
    output = json.loads(capsys.readouterr().out)

    assert exit_code == 0
    assert output["rows"] == 3
    assert output["unique_documents"] == 2
    assert output["duplicates"] == 1
    assert output["first_rows"][0]["source_id"] == "doc-1"
    assert output["first_rows"][0]["positive"] == "first"


def test_embedding_request_payload_shape(monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    calls: list[tuple[str, dict[str, Any], float, str | None]] = []

    def fake_post_json(
        url: str,
        payload: dict[str, Any],
        *,
        timeout: float,
        api_key: str | None = None,
    ) -> dict[str, Any]:
        calls.append((url, payload, timeout, api_key))
        return {"data": [{"embedding": [0.1, 0.2, 0.3]} for _ in payload["input"]]}

    monkeypatch.setattr(builder, "_post_json", fake_post_json)
    client = builder.HttpEmbeddingClient("http://embedding.test/v1/", "test-model", 3)

    assert client.embed(["alpha", "beta"]) == [[0.1, 0.2, 0.3], [0.1, 0.2, 0.3]]
    url, payload, timeout, api_key = calls[0]
    assert url == "http://embedding.test/v1/embeddings"
    assert payload == {"model": "test-model", "input": ["alpha", "beta"]}
    assert timeout == 120.0
    assert api_key is None


def test_id_is_stable_for_the_same_identity() -> None:
    builder = load_builder()
    first = builder.IndexDocument("docs", "doc-1", "first text")
    duplicate = builder.IndexDocument("docs", "doc-1", "different first text")

    assert first.source_id == duplicate.source_id
    expected_id = builder.stable_entity_id("docs", "doc-1")
    assert expected_id == builder.stable_entity_id("docs", "doc-1")
    assert expected_id != builder.stable_entity_id("other", "doc-1")
    first_entity = builder.MilvusRestClient.entity(first, [1.0])
    duplicate_entity = builder.MilvusRestClient.entity(duplicate, [1.0])
    assert first_entity["id"] == duplicate_entity["id"] == expected_id


def test_existing_collection_refuses_without_recreate(monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    milvus = FakeMilvus(exists=True)
    embedder = FakeEmbedder()
    monkeypatch.setattr(builder, "MilvusRestClient", lambda *_args, **_kwargs: milvus)
    monkeypatch.setattr(builder, "HttpEmbeddingClient", lambda *_args, **_kwargs: embedder)
    monkeypatch.setattr(urllib.request, "urlopen", forbidden_urlopen)

    exit_code = builder.main(["--input", "/dev/null", "--collection", "mix-v2-mining"])
    assert exit_code == 1
    assert milvus.calls == []
    assert embedder.calls == []
    assert milvus.exists


def test_recreate_replaces_an_existing_collection(tmp_path: Path) -> None:
    builder = load_builder()
    fixture = tmp_path / "pairs.jsonl"
    write_pairs(fixture, [row("docs", "doc-1", "first"), row("docs", "doc-1", "duplicate")])
    milvus = FakeMilvus(exists=True)
    embedder = FakeEmbedder()

    summary = builder.build_index(
        [fixture],
        collection="mix-v2-mining",
        embedder=embedder,
        milvus=milvus,
        embed_batch=2,
        insert_batch=2,
        dimension=3,
        recreate=True,
    )

    assert milvus.calls[0] == ("prepare", {"collection": "mix-v2-mining", "recreate": True})
    assert milvus.calls[1] == ("insert", {"collection": "mix-v2-mining", "count": 1})
    assert summary["recreated"] is True
    assert summary["unique_documents"] == 1
    assert summary["inserted"] == 1
    assert milvus.entities == [
        {
            "id": builder.stable_entity_id("docs", "doc-1"),
            "content": "first",
            "metadata": {"source": "docs", "source_id": "doc-1"},
            "vector": [5.0, 0.0, 1.0],
        }
    ]


def test_cli_defaults_are_compatible_with_the_miner() -> None:
    builder = load_builder()
    miner_spec = importlib.util.spec_from_file_location(
        "mine_negatives_defaults_check",
        REPO_ROOT / "scripts" / "mine_negatives.py",
    )
    assert miner_spec is not None
    assert miner_spec.loader is not None
    miner = importlib.util.module_from_spec(miner_spec)
    sys.modules[miner_spec.name] = miner
    miner_spec.loader.exec_module(miner)

    parser = builder.build_parser()
    assert parser.get_default("embedding_url") == miner.DEFAULT_EMBEDDING_URL
    assert parser.get_default("embedding_model") == miner.DEFAULT_EMBEDDING_MODEL
    assert parser.get_default("milvus_url") == miner.DEFAULT_MILVUS_URL
    assert parser.get_default("embedding_dimension") == str(miner.DEFAULT_EMBEDDING_DIMENSION)


def test_live_milvus_payload_shapes(monkeypatch: pytest.MonkeyPatch) -> None:
    builder = load_builder()
    calls: list[tuple[str, dict[str, Any], str | None]] = []

    class Response:
        def read(self) -> bytes:
            return json.dumps({"code": 0, "data": {"has": False, "insertCount": 1}}).encode()

        def __enter__(self) -> Response:
            return self

        def __exit__(self, *_args: object) -> bool:
            return False

    def fake_urlopen(request: Any, timeout: float | None = None) -> Response:
        assert isinstance(request, urllib.request.Request)
        calls.append(
            (
                str(request.full_url),
                json.loads(request.data.decode("utf-8")),
                request.headers.get("Authorization"),
            )
        )
        return Response()

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    client = builder.MilvusRestClient("http://milvus.test/", 1536, token="secret-token")

    assert client.prepare("mix-v2-mining", recreate=False) is False
    client.insert(
        "mix-v2-mining",
        [client.entity(builder.IndexDocument("docs", "doc-1", "content"), [0.1, 0.2, 0.3])],
    )

    create_url, create_payload, _ = calls[1]
    insert_url, insert_payload, _ = calls[2]
    assert create_url == "http://milvus.test/v2/vectordb/collections/create"
    assert create_payload == {
        "dbName": "default",
        "collectionName": "mix-v2-mining",
        "dimension": 1536,
        "metricType": "COSINE",
        "primaryFieldName": "id",
        "vectorFieldName": "vector",
    }
    assert insert_url == "http://milvus.test/v2/vectordb/entities/insert"
    assert insert_payload["dbName"] == "default"
    assert insert_payload["data"][0] == {
        "id": builder.stable_entity_id("docs", "doc-1"),
        "content": "content",
        "metadata": {"source": "docs", "source_id": "doc-1"},
        "vector": [0.1, 0.2, 0.3],
    }
    assert calls[0][2] == "Bearer secret-token"


def test_dry_run_limit_counts_only_the_requested_prefix(tmp_path: Path) -> None:
    builder = load_builder()
    fixture = tmp_path / "pairs.jsonl"
    write_pairs(fixture, [row("docs", "doc-1", "first"), row("docs", "doc-1", "duplicate")])
    counts = builder.count_unique_documents([fixture], limit=1)

    assert (counts.rows, counts.documents, counts.duplicates) == (1, 1, 0)


def test_parser_needs_a_collection() -> None:
    builder = load_builder()
    with pytest.raises(SystemExit, match="2"):
        builder.build_parser().parse_args([])


def test_post_json_helper_matches_the_miner() -> None:
    builder = load_builder()
    assert builder._post_json.__module__ == "mine_negatives_builder_dependency"
    assert callable(builder._post_json)

"""Tests for the dataset normalizers and the training mix builder."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path
from types import ModuleType
from typing import Any

import pytest

from lfm25_embedding_trainer.data import validate_pairs
from lfm25_embedding_trainer.datasets import (
    NORMALIZERS,
    UnknownNormalizerError,
    normalize_row,
    resolve_normalizer,
    suggest_normalizer,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
SCRIPT_PATH = REPO_ROOT / "scripts" / "build_training_mix.py"

FABLE_ROW: dict[str, Any] = {
    "source": "nemotron-cp-cpp",
    "model": "DeepSeek-R1",
    "session_id": "session-0001",
    "n_turns": 2,
    "messages": json.dumps(
        [
            {"role": "user", "content": "Write a program that sums two integers."},
            {
                "role": "assistant",
                "content": (
                    "```cpp\n#include <iostream>\n"
                    "int main() { int a = 0; int b = 0; std::cout << a + b; }\n```"
                ),
            },
        ]
    ),
    "metadata": json.dumps({"question": "Write a program that sums two integers."}),
    "split": "train",
}

MS_MARCO_ROW: dict[str, Any] = {
    "query_id": 42,
    "query": "what is a nebula",
    "positive_passages": [
        {
            "title": "Nebula",
            "url": "https://example.test/nebula",
            "passage_id": 7,
            "passage_text": "A nebula is a large cloud of gas and dust in space.",
        }
    ],
}

NATURAL_QUESTIONS_ROW: dict[str, Any] = {
    "question": "who wrote the play hamlet",
    "answer": ["William Shakespeare"],
}

HOTPOTQA_ROW: dict[str, Any] = {
    "id": "hotpot-0001",
    "question": "Which magazine was started first, Arthur's Magazine or First for Women?",
    "answer": "Arthur's Magazine",
    "supporting_facts": {"title": ["Arthur's Magazine", "First for Women"], "sent_id": [0, 0]},
    "context": {
        "title": ["Arthur's Magazine", "First for Women"],
        "sentences": [
            ["Arthur's Magazine was an American literary periodical published in the 1840s."],
            ["First for Women is a woman's magazine that has been published since 1989."],
        ],
    },
}

CODESEARCHNET_ROW: dict[str, Any] = {
    "repository": "owner/project",
    "path": "src/thing.py",
    "func_name": "thing",
    "whole_func_string": "def thing(value):\n    return value + 1\n",
    "language": "python",
    "code": "def thing(value):\n    return value + 1\n",
    "docstring": "Add one to the value.\n\nArgs:\n    value: the number\n",
    "sha1": "abc123",
}

FIXTURES: dict[str, dict[str, Any]] = {
    "fable": FABLE_ROW,
    "ms-marco": MS_MARCO_ROW,
    "natural-questions": NATURAL_QUESTIONS_ROW,
    "hotpotqa": HOTPOTQA_ROW,
    "codesearchnet": CODESEARCHNET_ROW,
}


def load_builder() -> ModuleType:
    """Import the mix builder script by path so the tests never need an install."""
    spec = importlib.util.spec_from_file_location("build_training_mix_under_test", SCRIPT_PATH)
    assert spec is not None
    assert spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> Path:
    """Write rows as a JSONL file and return the path."""
    path.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
    )
    return path


def build_fable_rows(count: int) -> list[dict[str, Any]]:
    """Build Fable trace rows with distinct sessions and documents."""
    rows: list[dict[str, Any]] = []
    for index in range(count):
        row = dict(FABLE_ROW)
        row["session_id"] = f"session-{index:04d}"
        row["messages"] = json.dumps(
            [
                {"role": "user", "content": f"Write a program that sums {index} integers."},
                {
                    "role": "assistant",
                    "content": (
                        "```cpp\n#include <iostream>\n"
                        f"int main() {{ int total = {index}; std::cout << total; }}\n```"
                    ),
                },
            ]
        )
        rows.append(row)
    return rows


def build_ms_marco_rows(count: int) -> list[dict[str, Any]]:
    """Build MS MARCO rows with distinct queries and passages."""
    return [
        {
            "query_id": index,
            "query": f"what is retrieval corpus number {index}",
            "positive_passages": [
                {
                    "title": f"Corpus {index}",
                    "passage_id": index,
                    "passage_text": f"Corpus {index} is a passage about retrieval number {index}.",
                }
            ],
        }
        for index in range(count)
    ]


def build_specs(
    builder: ModuleType,
    directory: Path,
    fable_rows: int = 12,
    marco_rows: int = 12,
) -> list[Any]:
    """Write two synthetic datasets and return their specs."""
    fable = write_jsonl(directory / "fable.jsonl", build_fable_rows(fable_rows))
    marco = write_jsonl(directory / "msmarco.jsonl", build_ms_marco_rows(marco_rows))
    return [
        builder._parse_spec(f"fable={fable}"),
        builder._parse_spec(f"msmarco={marco}"),
    ]


def test_every_documented_dataset_has_a_normalizer() -> None:
    assert set(NORMALIZERS) == {
        "fable",
        "pairs",
        "code-passage",
        "ms-marco",
        "natural-questions",
        "hotpotqa",
        "codesearchnet",
    }


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_normalizer_maps_a_fixture_row(name: str) -> None:
    normalizer = resolve_normalizer(name)
    pair = normalizer(FIXTURES[name], "mix-source")
    assert pair is not None
    assert pair["source"] == "mix-source"
    assert pair["query"].strip()
    assert pair["positive"].strip()
    assert pair["source_id"].strip()
    assert set(pair) <= {"query", "positive", "source", "source_id", "query_id", "group_id"}


@pytest.mark.parametrize("name", sorted(FIXTURES))
def test_normalized_row_validates_in_the_pair_schema(name: str, tmp_path: Path) -> None:
    pair = normalize_row(FIXTURES[name], "mix-source", normalizer=resolve_normalizer(name))
    assert pair is not None
    path = write_jsonl(tmp_path / "pair.jsonl", [pair])
    summary = validate_pairs(path)
    assert summary["pairs"] == 1
    assert summary["sources"] == {"mix-source": 1}


def test_fable_normalizer_keeps_the_request_and_the_code() -> None:
    pair = normalize_row(FABLE_ROW, "fable-traces")
    assert pair is not None
    assert pair["query"] == "Write a program that sums two integers."
    assert "int main()" in pair["positive"]
    assert pair["source_id"].startswith("nemotron-cp-cpp:")
    assert pair["group_id"] == "nemotron-cp-cpp:session-0001"


def test_ms_marco_normalizer_uses_the_passage_id() -> None:
    pair = normalize_row(MS_MARCO_ROW, "msmarco")
    assert pair is not None
    assert pair["query"] == "what is a nebula"
    assert pair["positive"].startswith("A nebula")
    assert pair["source_id"] == "ms-marco:7"
    assert pair["query_id"] == "42"


def test_natural_questions_normalizer_uses_the_answer() -> None:
    pair = normalize_row(NATURAL_QUESTIONS_ROW, "nq")
    assert pair is not None
    assert pair["query"] == "who wrote the play hamlet"
    assert pair["positive"] == "William Shakespeare"
    assert pair["source_id"].startswith("nq:")


def test_hotpotqa_normalizer_uses_the_supporting_passages() -> None:
    pair = normalize_row(HOTPOTQA_ROW, "hotpot")
    assert pair is not None
    assert pair["query"].startswith("Which magazine")
    assert "Arthur's Magazine was an American literary periodical" in pair["positive"]
    assert pair["source_id"].startswith("hotpotqa:")
    assert pair["group_id"] is not None


def test_codesearchnet_normalizer_uses_the_docstring_and_the_function() -> None:
    pair = normalize_row(CODESEARCHNET_ROW, "codesearchnet")
    assert pair is not None
    assert pair["query"] == "Add one to the value."
    assert "return value + 1" in pair["positive"]
    assert pair["source_id"] == "codesearchnet:abc123"
    assert pair["group_id"] == "codesearchnet:owner/project"


@pytest.mark.parametrize(
    ("name", "row"),
    [
        ("fable", {"source": "nemotron-cp-cpp", "messages": "[]"}),
        ("fable", {"messages": json.dumps([{"role": "user", "content": "hello"}])}),
        ("ms-marco", {"query": "a query without passages"}),
        ("ms-marco", {"positive_passages": [{"passage_id": 1, "passage_text": "text"}]}),
        ("natural-questions", {"question": "a question without an answer"}),
        ("natural-questions", {"answer": ["an answer without a question"]}),
        ("hotpotqa", {"question": "a question without a context"}),
        ("hotpotqa", {"context": {"title": [], "sentences": []}}),
        ("codesearchnet", {"docstring": "summary only"}),
        ("codesearchnet", {"whole_func_string": "def f():\n    pass\n"}),
    ],
)
def test_unusable_rows_are_rejected(name: str, row: dict[str, Any]) -> None:
    assert resolve_normalizer(name)(row, "mix-source") is None


def test_unknown_normalizer_is_reported() -> None:
    with pytest.raises(UnknownNormalizerError) as error:
        resolve_normalizer("not-a-dataset")
    assert "ms-marco" in str(error.value)


def test_normalizer_is_suggested_from_a_dataset_name() -> None:
    assert suggest_normalizer("sentence-transformers/msmarco") == "ms-marco"
    assert suggest_normalizer("google-research-datasets/nq_open") == "natural-questions"
    assert suggest_normalizer("unknown-dataset") is None


def test_allocation_follows_the_requested_proportions() -> None:
    builder = load_builder()
    allocated = builder.allocate_rows(
        {"a": 100, "b": 100},
        {"a": 0.75, "b": 0.25},
        50,
    )
    assert allocated == {"a": 38, "b": 12}


def test_allocation_hands_rows_to_a_source_that_can_fill_them() -> None:
    builder = load_builder()
    allocated = builder.allocate_rows(
        {"a": 10, "b": 100},
        {"a": 0.5, "b": 0.5},
        50,
    )
    assert sum(allocated.values()) == 50
    assert allocated["a"] == 10


def test_mix_sampling_is_deterministic(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    weights = {"fable": 0.5, "msmarco": 0.5}
    first_output = tmp_path / "mix-one"
    second_output = tmp_path / "mix-two"
    first = builder.build_mix(specs, weights, first_output, (0.8, 0.1, 0.1), 7)
    second = builder.build_mix(specs, weights, second_output, (0.8, 0.1, 0.1), 7)
    assert (first_output / "mix.jsonl").read_text(encoding="utf-8") == (
        second_output / "mix.jsonl"
    ).read_text(encoding="utf-8")
    assert first["totals"]["selected_rows"] == second["totals"]["selected_rows"]
    assert [entry["selected_rows"] for entry in first["datasets"]] == [
        entry["selected_rows"] for entry in second["datasets"]
    ]
    for partition in ("train", "dev", "test"):
        assert (first_output / f"{partition}.jsonl").read_text(encoding="utf-8") == (
            second_output / f"{partition}.jsonl"
        ).read_text(encoding="utf-8")


def test_mix_sampling_keeps_the_requested_share(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path, fable_rows=30, marco_rows=10)
    weights = {"fable": 0.75, "msmarco": 0.25}
    report = builder.build_mix(specs, weights, tmp_path / "mix", (0.8, 0.1, 0.1), 7)
    selected = {entry["spec"]["name"]: entry["selected_rows"] for entry in report["datasets"]}
    assert selected["fable"] == 30
    assert selected["msmarco"] == 10
    assert report["totals"]["selected_rows"] == 40
    assert report["totals"]["shortfall"] == 0


def test_a_source_that_cannot_fill_its_share_hands_the_rows_over(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path, fable_rows=12, marco_rows=12)
    weights = {"fable": 0.75, "msmarco": 0.25}
    report = builder.build_mix(specs, weights, tmp_path / "mix", (0.8, 0.1, 0.1), 7)
    selected = {entry["spec"]["name"]: entry["selected_rows"] for entry in report["datasets"]}
    assert selected["fable"] == 12
    assert selected["msmarco"] == 12
    assert report["totals"]["selected_rows"] == 24
    shortfall = {entry["spec"]["name"]: entry["shortfall"] for entry in report["datasets"]}
    assert shortfall["fable"] == 6


def test_final_split_is_document_disjoint(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    weights = {"fable": 0.5, "msmarco": 0.5}
    output = tmp_path / "mix"
    builder.build_mix(specs, weights, output, (0.8, 0.1, 0.1), 7)
    documents: dict[str, set[tuple[str, str]]] = {}
    for partition in ("train", "dev", "test"):
        path = output / f"{partition}.jsonl"
        assert path.is_file()
        documents[partition] = set()
        for row in json_lines(path):
            documents[partition].add((row["source"], row["source_id"]))
    assert not documents["train"] & documents["dev"]
    assert not documents["train"] & documents["test"]
    assert not documents["dev"] & documents["test"]


def test_mix_report_holds_the_per_source_counts(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    weights = {"fable": 0.5, "msmarco": 0.5}
    output = tmp_path / "mix"
    report = builder.build_mix(specs, weights, output, (0.8, 0.1, 0.1), 7)
    assert report["seed"] == 7
    assert report["fractions"] == {"train": 0.8, "dev": 0.1, "test": 0.1}
    names = [entry["spec"]["name"] for entry in report["datasets"]]
    assert names == ["fable", "msmarco"]
    for entry in report["datasets"]:
        assert entry["input_rows"] == 12
        assert entry["kept_rows"] == 12
        assert entry["rejected_rows"] == 0
        assert set(entry["final_counts"]) == {"train", "dev", "test"}
        assert sum(entry["final_counts"].values()) == entry["selected_rows"]
    assert report["overlap"]["zero_document_overlap"] is True
    written = json.loads((output / "mix-report.json").read_text(encoding="utf-8"))
    assert written["totals"]["selected_rows"] == report["totals"]["selected_rows"]


def test_pairs_of_the_mix_validate_in_the_pair_schema(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    weights = {"fable": 0.5, "msmarco": 0.5}
    output = tmp_path / "mix"
    builder.build_mix(specs, weights, output, (0.8, 0.1, 0.1), 7)
    summary = validate_pairs(output / "mix.jsonl")
    assert summary["pairs"] == 24
    assert set(summary["sources"]) == {"fable", "msmarco"}


def test_dry_run_reports_without_writing(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    weights = {"fable": 0.5, "msmarco": 0.5}
    output = tmp_path / "mix"
    report = builder.build_mix(specs, weights, output, (0.8, 0.1, 0.1), 7, dry_run=True)
    assert report["dry_run"] is True
    assert report["totals"]["selected_rows"] == 24
    assert not output.exists()


def test_cli_dry_run_prints_the_report(tmp_path: Path, capsys: pytest.CaptureFixture) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    output = tmp_path / "mix"
    code = builder.main(
        [
            "--dataset",
            f"fable={specs[0].location}",
            "--dataset",
            f"msmarco={specs[1].location}",
            "--proportion",
            "fable=0.5",
            "--proportion",
            "msmarco=0.5",
            "--output-dir",
            str(output),
            "--fractions",
            "0.8",
            "0.1",
            "0.1",
            "--seed",
            "7",
            "--dry-run",
        ]
    )
    assert code == 0
    printed = json.loads(capsys.readouterr().out)
    assert printed["dry_run"] is True
    assert [entry["spec"]["name"] for entry in printed["datasets"]] == ["fable", "msmarco"]
    assert printed["datasets"][0]["input_rows"] == 12
    assert printed["datasets"][0]["kept_rows"] == 12
    assert not output.exists()


def test_cli_writes_the_partitions_and_the_report(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    output = tmp_path / "mix"
    code = builder.main(
        [
            "--dataset",
            f"fable={specs[0].location}",
            "--dataset",
            f"msmarco={specs[1].location}",
            "--proportion",
            "fable=0.5",
            "--proportion",
            "msmarco=0.5",
            "--output-dir",
            str(output),
            "--seed",
            "7",
        ]
    )
    assert code == 0
    for name in ("train.jsonl", "dev.jsonl", "test.jsonl", "mix.jsonl", "mix-report.json"):
        assert (output / name).is_file()
    assert (output / "intermediate" / "fable.jsonl").is_file()
    assert (output / "intermediate" / "msmarco.jsonl").is_file()


def test_cli_reports_a_missing_proportion(tmp_path: Path) -> None:
    builder = load_builder()
    specs = build_specs(builder, tmp_path)
    code = builder.main(
        [
            "--dataset",
            f"fable={specs[0].location}",
            "--output-dir",
            str(tmp_path / "mix"),
            "--dry-run",
        ]
    )
    assert code == 2


def test_hf_spec_without_the_datasets_library_names_the_dependency(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    builder = load_builder()

    def missing(name: str, *args: Any, **kwargs: Any) -> Any:
        raise ModuleNotFoundError(f"No module named {name!r}")

    monkeypatch.setattr(builder.importlib, "import_module", missing)
    with pytest.raises(builder.MissingDatasetLibraryError) as error:
        builder._require_datasets()
    assert "datasets" in str(error.value)


def json_lines(path: Path) -> list[dict[str, Any]]:
    """Read the rows of a JSONL file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]

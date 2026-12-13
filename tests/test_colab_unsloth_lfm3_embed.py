"""Tests for the Colab script that runs Unsloth's embedding recipe on LFM3.

The script only trains on a Colab VM, so these cover the parts that decide what
it trains on, plus the recipe choices that must not drift.
"""

import importlib.util
import json
import pathlib

import pytest

DEPLOY = pathlib.Path(__file__).resolve().parents[1] / "deploy"
SCRIPT = DEPLOY / "colab_unsloth_lfm3_embed.py"


def recipe():
    spec = importlib.util.spec_from_file_location("colab_unsloth_lfm3_embed", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def row(query, positives, negatives):
    return {
        "query": query,
        "positive": positives,
        "negatives": [{"text": text, "source": "s", "source_id": text} for text in negatives],
    }


def write_rows(tmp_path, rows):
    path = tmp_path / "mined.jsonl"
    path.write_text("".join(json.dumps(item) + "\n" for item in rows), encoding="utf-8")
    return path


def test_rows_become_the_loss_columns_and_short_rows_are_counted(tmp_path):
    module = recipe()
    path = write_rows(
        tmp_path,
        [
            row("q1", "p1", ["n1", "n2", "n3", "n4"]),
            row("q2", "p2", ["n1", "n2"]),
            row("q3", "p3", ["m1", "m2", "m3"]),
        ],
    )
    rows, dropped = module.training_rows(path, 3)
    assert dropped == 1
    assert rows == [
        {
            "anchor": "q1",
            "positive": "p1",
            "negative_1": "n1",
            "negative_2": "n2",
            "negative_3": "n3",
        },
        {
            "anchor": "q3",
            "positive": "p3",
            "negative_1": "m1",
            "negative_2": "m2",
            "negative_3": "m3",
        },
    ]


def test_a_file_with_no_usable_row_is_refused(tmp_path):
    module = recipe()
    path = write_rows(tmp_path, [row("q", "p", ["only-one"])])
    with pytest.raises(ValueError, match="no row"):
        module.training_rows(path, 3)


def test_the_query_column_uses_the_query_prompt_and_every_document_the_document_prompt():
    module = recipe()
    assert module.prompt_map(2) == {
        "anchor": "query",
        "positive": "document",
        "negative_1": "document",
        "negative_2": "document",
    }


def test_the_evaluator_can_be_wrapped_by_sentence_transformers():
    module = recipe()
    evaluator = module.RetrievalEvaluator(pathlib.Path("dev.jsonl"), 32)
    assert len(list(evaluator)) == 1 and len(evaluator) == 1
    assert evaluator.primary_metric == "mrr"


def test_only_scalar_metrics_reach_the_trainer():
    module = recipe()
    report = {
        "queries": 2000,
        "mrr": 0.41,
        "ok": True,
        "per_source": {"a": {"mrr": 0.9}},
        "definition": {"mrr": "best rank"},
    }
    assert module.float_metrics(report) == {"queries": 2000.0, "mrr": 0.41}
    # evaluate_retrieval returns its scores under "metrics"; one run looked for
    # "mrr" at the top level and raised KeyError inside SequentialEvaluator.
    wrapped = {"metric_definitions": {"mrr": "best rank"}, "metrics": report, "per_source": {}}
    assert module.float_metrics(wrapped["metrics"])["mrr"] == 0.41


def test_the_evaluator_reads_the_metrics_table(monkeypatch):
    module = recipe()
    sent = {}

    def fake_retrieval(encoder, pairs_path):
        sent["shapes"] = [encoder.encode(["a"], prompt_name="query").shape]
        return {"metrics": {"mrr": 0.5, "recall_at_10": 0.9, "ok": True}, "per_source": {"s": 1}}

    class FakeModel:
        def encode(self, texts, prompt_name, batch_size, convert_to_numpy, show_progress_bar):
            return [[0.1, 0.2] for _ in texts]

    monkeypatch.setitem(
        __import__("sys").modules,
        "lfm25_embedding_trainer.evaluation",
        type("E", (), {"evaluate_retrieval": fake_retrieval}),
    )
    evaluator = module.RetrievalEvaluator(pathlib.Path("dev.jsonl"), 4)
    assert evaluator(FakeModel()) == {"mrr": 0.5, "recall_at_10": 0.9}


def test_the_recipe_keeps_the_pinned_stack_and_uses_the_trainer_for_logging_and_resume():
    # The docstring names the notebook's pin to explain why it is not used.
    source = SCRIPT.read_text(encoding="utf-8").split('"""', 2)[2]
    assert "4.57.6" not in source
    # One run resolved Unsloth normally and rewrote the VM: protobuf 3.20.3 and
    # an Unsloth from March 2025. It goes in without dependencies, pinned.
    assert '"--no-deps"' in source
    assert "git+https://github.com/unslothai/unsloth.git@" in source
    assert "constraints" not in source and "companions" not in source
    # The trainer is imported from the extracted source, not from an editable install.
    assert 'sys.path.insert(0, str(ROOT / "repo" / "src"))' in source
    assert "report_to=[" in source and '"wandb"' in source
    assert "resume_from_checkpoint=True" in source
    # About 20,000 tokens a step without checkpointing ran out of memory on the L4.
    # transformers 5.24's Trainer passes every_n_layers and offload, which the
    # Sentence Transformers model rejects; the model is switched on before it.
    enable = "model.gradient_checkpointing_enable(gradient_checkpointing_kwargs="
    assert enable + '{"use_reentrant": False})' in source
    assert "gradient_checkpointing=False" in source
    assert "every_n_layers=" not in source
    assert "use_gradient_checkpointing=gradient_checkpointing" in source
    assert "enable_input_require_grads()" in source
    assert "load_best_model_at_end=load_best" in source
    assert 'load_best=backend == "unsloth"' in source
    assert "metric_for_best_model=" in source
    assert "adapt_unsloth(llama)" in source
    # Unsloth may not load on the stack LFM3 needs; the recipe must still run.
    assert 'choices=["auto", "unsloth", "sentence-transformers"]' in source
    assert '"backend": backend' in source
    # ST 5.x's MultipleNegativesRankingLoss has no symmetric argument.
    assert "MultipleNegativesRankingLoss(model, scale=20.0)" in source
    # The hand-rolled arm lost 150 trained steps to datetime.UTC on the VM.
    # Unsloth's compiled first step ran out of memory on a 22 GiB L4; its own
    # switch turns compilation off, and it must be set before Unsloth imports.
    assert 'os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"' in source
    assert source.index('os.environ["UNSLOTH_COMPILE_DISABLE"]') < source.index(
        "backend = choose_backend(args.backend)"
    )
    assert "datetime.now(datetime.UTC)" not in source
    assert "from datetime import UTC" not in source
    assert "pooling_mode_lasttoken" in (
        pathlib.Path(__file__).resolve().parents[1] / "scripts/package_lfm3_st.py"
    ).read_text(encoding="utf-8")

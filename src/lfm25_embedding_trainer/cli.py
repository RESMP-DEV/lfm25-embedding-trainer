from __future__ import annotations

import json
from pathlib import Path
from typing import Annotated

import typer

from .data import link_retrieval_pairs, prepare_pairs, read_jsonl, validate_pairs
from .evaluation import evaluate as evaluate_model
from .evaluation import evaluate_reranker as evaluate_reranker_model
from .modeling import EmbeddingEncoder
from .splitting import sample_pairs_by_source, split_pairs
from .sweep import run_sweep
from .training import TrackingConfig
from .training import train as train_model

app = typer.Typer(no_args_is_help=True)


@app.command("prepare")
def prepare(
    input_path: Path,
    output: Path = Path("data/pairs.jsonl"),
    query_field: str = "query",
    positive_field: str = "positive",
    id_field: str = "id",
    source: str = "default",
    source_field: str | None = None,
    group_field: str | None = None,
) -> None:
    """Map an arbitrary JSONL dataset into the trainer's pair schema."""
    count = prepare_pairs(
        input_path,
        output,
        query_field=query_field,
        positive_field=positive_field,
        id_field=id_field,
        source=source,
        source_field=source_field,
        group_field=group_field,
    )
    typer.echo(f"wrote {count} pairs to {output}")


@app.command("validate")
def validate(input_path: Path) -> None:
    """Validate pair fields and report dataset statistics."""
    typer.echo(json.dumps(validate_pairs(input_path), indent=2))


@app.command("link")
def link(
    queries: Path,
    documents: Path,
    output: Path = Path("data/pairs.jsonl"),
    query_field: str = "query",
    positive_ids_field: str = "positive_ids",
    document_id_field: str = "id",
    text_field: str = "text",
    group_field: str | None = "group_id",
    source: str = "default",
) -> None:
    """Join labeled queries to a separate document corpus by stable document ID."""
    count = link_retrieval_pairs(
        queries,
        documents,
        output,
        query_field=query_field,
        positive_ids_field=positive_ids_field,
        document_id_field=document_id_field,
        text_field=text_field,
        group_field=group_field,
        source=source,
    )
    typer.echo(f"wrote {count} pairs to {output}")


@app.command("split")
def split(
    input_path: Path,
    output_directory: Path = Path("data/splits"),
    dev_ratio: float = 0.1,
    test_ratio: float = 0.1,
) -> None:
    """Create deterministic, document-group-safe train/dev/test splits."""
    typer.echo(
        json.dumps(split_pairs(input_path, output_directory, dev_ratio, test_ratio), indent=2)
    )


@app.command("sample")
def sample(
    input_path: Path,
    output: Path = Path("data/evaluation-sample.jsonl"),
    per_source: Annotated[int, typer.Option(min=1)] = 250,
) -> None:
    """Create a deterministic source-stratified sample of complete query labels."""
    typer.echo(json.dumps(sample_pairs_by_source(input_path, output, per_source), indent=2))


@app.command("train")
def train(
    pairs: Path,
    output: Path = Path("models/lfm25-embeddings"),
    config: Path = Path("configs/train.toml"),
    device: str = typer.Option("auto", help="auto, cuda (including ROCm), mps, or cpu"),
    validation_pairs: Path | None = None,
    wandb_mode: str = typer.Option("disabled", help="disabled, offline, or online"),
    wandb_project: str = typer.Option("lfm25-embedding-trainer"),
    wandb_entity: str | None = None,
    wandb_run_name: str | None = None,
    wandb_group: str | None = typer.Option(None, help="Group runs of one sweep together"),
) -> None:
    """Fine-tune LFM2.5 Embedding with symmetric multi-positive InfoNCE."""
    if wandb_mode not in {"disabled", "offline", "online"}:
        raise typer.BadParameter("must be disabled, offline, or online", param_hint="wandb-mode")
    train_model(
        pairs,
        output,
        config,
        device,
        TrackingConfig(
            mode=wandb_mode,
            project=wandb_project,
            entity=wandb_entity,
            run_name=wandb_run_name,
            group=wandb_group,
        ),
        validation_pairs,
    )


@app.command("sweep")
def sweep(
    pairs: Path,
    validation_pairs: Path,
    output: Path = Path("models/optuna-sweep"),
    config: Path = Path("configs/cuda.toml"),
    trials: Annotated[int, typer.Option(min=1)] = 6,
    steps_per_trial: Annotated[int, typer.Option(min=1)] = 250,
    device: str = typer.Option("auto", help="auto, cuda (including ROCm), mps, or cpu"),
    wandb_mode: str = typer.Option("online", help="disabled, offline, or online"),
    wandb_project: str = typer.Option("lfm25-embedding-trainer"),
    wandb_entity: str | None = None,
    study_name: str = typer.Option("lfm25-embedding-optuna"),
    batch_sizes: str = typer.Option(
        "",
        help=(
            "Comma-separated batch sizes to search, for example 32,128,512. "
            "Batch size is the in-batch negative count for the contrastive "
            "objective, so it is searched jointly with learning rate and "
            "temperature. Empty keeps the base config batch size."
        ),
    ),
) -> None:
    """Select hyperparameters with Optuna using validation MRR."""
    if wandb_mode not in {"disabled", "offline", "online"}:
        raise typer.BadParameter("must be disabled, offline, or online", param_hint="wandb-mode")
    parsed_batch_sizes: tuple[int, ...] = ()
    if batch_sizes:
        values = []
        for part in batch_sizes.split(","):
            part = part.strip()
            if not part:
                continue
            value = int(part)
            if value < 1:
                raise typer.BadParameter("batch sizes must be positive", param_hint="batch-sizes")
            values.append(value)
        if not values:
            raise typer.BadParameter("batch sizes must not be empty", param_hint="batch-sizes")
        parsed_batch_sizes = tuple(sorted(set(values)))
    result = run_sweep(
        pairs,
        validation_pairs,
        config,
        output,
        trials=trials,
        steps_per_trial=steps_per_trial,
        device=device,
        wandb_mode=wandb_mode,
        wandb_project=wandb_project,
        wandb_entity=wandb_entity,
        study_name=study_name,
        batch_sizes=parsed_batch_sizes,
    )
    typer.echo(json.dumps(result, indent=2))


@app.command("evaluate")
def evaluate(
    model: str,
    pairs: Path,
    output: Path = Path("artifacts/evaluation.json"),
    revision: str = "main",
    device: str = "auto",
    batch_size: Annotated[int, typer.Option(min=1)] = 32,
) -> None:
    """Evaluate a Hub model or local checkpoint on labeled retrieval pairs."""
    encoder = EmbeddingEncoder(model, revision=revision, device=device)
    metrics = evaluate_model(encoder, pairs, batch_size=batch_size)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(metrics, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(metrics, indent=2))


@app.command("rerank-evaluate")
def rerank_evaluate(
    model: str,
    pairs: Path,
    retriever: str | None = typer.Option(
        None, help="optional dense encoder checkpoint or Hub model used to select top-k candidates"
    ),
    top_k: Annotated[int, typer.Option(min=1)] = 50,
    candidate_corpus: Path | None = None,
    corpus_mode: str = typer.Option(
        "augment", help="augment adds the pool to the positives, replace uses the pool"
    ),
    batch_size: Annotated[int, typer.Option(min=1)] = 16,
    device: str = "auto",
    output: Path = Path("artifacts/rerank_evaluation.json"),
) -> None:
    """Evaluate a yes/no-logit reranker with MRR and Recall@1/5/10."""
    if corpus_mode not in {"augment", "replace"}:
        raise typer.BadParameter("must be augment or replace", param_hint="corpus-mode")
    from .reranker import Qwen3RerankerScorer

    scorer = Qwen3RerankerScorer(model, device=device, batch_size=batch_size)
    encoder = None
    if retriever is not None:
        from .modeling import EmbeddingEncoder

        encoder = EmbeddingEncoder(retriever, device=device)
    report = evaluate_reranker_model(
        scorer,
        pairs,
        encoder=encoder,
        top_k=top_k,
        candidate_corpus=candidate_corpus,
        corpus_mode=corpus_mode,
        batch_size=batch_size,
        device=device,
    )
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    typer.echo(json.dumps(report, indent=2))


@app.command("embed")
def embed(
    model: str,
    input_path: Path,
    output: Path = Path("artifacts/embeddings.jsonl"),
    text_field: str = "text",
    id_field: str = "id",
    revision: str = "main",
    device: str = "auto",
    batch_size: Annotated[int, typer.Option(min=1)] = 32,
    max_length: Annotated[int, typer.Option(min=1)] = 512,
    prompt_name: str = typer.Option(
        "document", help="query for search inputs or document for indexed passages"
    ),
) -> None:
    """Encode a JSONL file and write IDs with normalized embedding vectors."""
    if prompt_name not in {"query", "document"}:
        raise typer.BadParameter("must be query or document", param_hint="prompt-name")
    rows = list(read_jsonl(input_path))
    if not rows:
        raise typer.BadParameter("input dataset is empty", param_hint="input-path")
    encoder = EmbeddingEncoder(model, revision=revision, device=device)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf-8") as handle:
        for start in range(0, len(rows), batch_size):
            batch = rows[start : start + batch_size]
            texts = [str(row[text_field]) for row in batch]
            vectors = encoder.encode(
                texts,
                max_length=max_length,
                prompt_name=prompt_name,
            )
            for row, vector in zip(batch, vectors, strict=True):
                handle.write(json.dumps({"id": row[id_field], "embedding": vector.tolist()}) + "\n")
    typer.echo(f"wrote {len(rows)} embeddings to {output}")


if __name__ == "__main__":
    app()

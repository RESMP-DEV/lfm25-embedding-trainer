# LFM2.5 Embedding Trainer

Fine-tune [LiquidAI/LFM2.5-Embedding-350M](https://huggingface.co/LiquidAI/LFM2.5-Embedding-350M)
for dense retrieval using your own query-document pairs.

This repository provides a small, auditable training pipeline rather than a framework-specific
dataset. It includes:

- symmetric multi-positive InfoNCE training;
- the checkpoint's native CLS pooling, asymmetric query/document prompts, and L2 normalization;
- deterministic document/group-safe train, development, and test splits;
- Recall@1/5/10 and mean reciprocal rank evaluation;
- Optuna hyperparameter selection on development MRR;
- optional online or offline Weights & Biases tracking;
- atomic progress files, pinned model revisions, dataset hashes, and training receipts; and
- JSONL embedding export for downstream vector databases or search systems.

## Install

Python 3.11–3.13 is supported. [uv](https://docs.astral.sh/uv/) is recommended:

```bash
git clone https://github.com/RESMP-DEV/lfm25-embedding-trainer.git
cd lfm25-embedding-trainer
uv sync --extra train --extra dev
```

PyTorch selects NVIDIA CUDA, AMD ROCm, Apple MPS, or CPU automatically. PyTorch intentionally
reports ROCm devices as `cuda`; use `--device cuda` on AMD. ROCm requires a hardware-matched
PyTorch build rather than the default Linux PyTorch wheel. See [Fine-tuning on AMD ROCm](docs/AMD_ROCM.md).

The FP16 path is live-validated on an 8 GB Radeon RX 5700 (`gfx1010`) with ROCm 7.14 and
PyTorch 2.12. See the [sanitized hardware receipt](docs/receipts/amd-rx5700-rocm714-smoke.json).

An optional NVIDIA container workflow is provided for users who prefer a frozen image over a
native environment. See [Training with NVIDIA Docker](docs/DOCKER.md). Docker is not required.
CUDA model loading and embedding export are live-validated on a 24 GB RTX 3090 Ti; see the
[sanitized container receipt](docs/receipts/nvidia-rtx3090ti-cuda-container.json).

Resumable training on a Colab NVIDIA L4 (22 GB) is measured in the
[L4 receipt](docs/receipts/nvidia-l4-colab-resumable.json): 8-bit AdamW at batch 8 reserves 20.9 GiB,
and a run split across runtimes resumed from the Hub with its optimizer state. `deploy/colab_embed_hard.py`
runs a plan there in chunks that are each pushed before the next starts. The settings per GPU tier live in
`lfm25_embedding_trainer.gpu_profiles`; a tier without a measurement is refused, not guessed.

## Why the embedding checkpoint?

`LFM2.5-Encoder-350M` is a bidirectional backbone. `LFM2.5-Embedding-350M` starts from that
architecture but has already received Liquid's retrieval-specific contrastive, multilingual,
distillation, and hard-negative training. It also defines the inference contract used by its
published retrieval results: CLS pooling plus `query: ` and `document: ` prefixes.

This project therefore fine-tunes the **embedding checkpoint**, not the encoder checkpoint.
Versions `0.1.x` and `0.2.x` incorrectly initialized from `LFM2.5-Encoder-350M`, applied mean
pooling, and omitted the asymmetric prompts. Version `0.3.0` corrects all three behaviors. Treat
checkpoints produced by the older path as a separate experiment; they are not drop-in compatible,
and moving to `0.3.0` requires rebuilding document embeddings.

An end-to-end one-step smoke run (including the real model download and checkpoint save) is:

```bash
uv run lfm25-embed train examples/pairs.jsonl \
  --config configs/smoke.toml --output models/smoke
```

## Pair format

Training data is UTF-8 JSONL with one object per query-positive pair:

```json
{"query":"reset a wireless router","positive":"Hold the reset button for ten seconds.","source":"support","source_id":"router-reset"}
```

Required fields:

| Field | Meaning |
|---|---|
| `query` | Query or task text presented to the retriever |
| `positive` | Document that should be retrieved |
| `source` | Dataset/domain label used for namespacing and stratified sampling |
| `source_id` | Stable document identifier; repeated queries may share it |
| `group_id` | Optional parent ID that keeps chunks or related records in one split |

If your fields have different names, map them without writing code:

```bash
uv run lfm25-embed prepare my-data.jsonl \
  --output data/pairs.jsonl \
  --query-field question \
  --positive-field answer \
  --id-field document_id \
  --source my-dataset \
  --group-field parent_document_id

uv run lfm25-embed validate data/pairs.jsonl
```

If queries and documents are stored separately, link relevance labels by stable document ID:

```bash
uv run lfm25-embed link queries.jsonl documents.jsonl \
  --output data/pairs.jsonl --source my-dataset
```

See [Training on your own data](docs/OWN_DATA.md) for dataset construction and evaluation
guidance.

## Split, train, and evaluate

Never tune on the test set. First create deterministic splits keyed by `source` and
`group_id`/`source_id`:

```bash
uv run lfm25-embed split data/pairs.jsonl --output-directory data/splits
```

For CPU or Apple MPS, start with the FP32 configuration:

```bash
uv run lfm25-embed train data/splits/train.jsonl \
  --config configs/train.toml \
  --output models/lfm25-my-data \
  --validation-pairs data/splits/dev.jsonl
```

For a BF16 CUDA GPU, use:

```bash
uv run lfm25-embed train data/splits/train.jsonl \
  --config configs/cuda.toml \
  --output models/lfm25-my-data \
  --validation-pairs data/splits/dev.jsonl \
  --device cuda
```

For an AMD Ryzen APU or Radeon GPU with a supported ROCm PyTorch build, start with validated
FP16 and the conservative AMD profile:

```bash
uv run lfm25-embed train data/splits/train.jsonl \
  --config configs/amd-rocm.toml \
  --output models/lfm25-my-data-rocm \
  --validation-pairs data/splits/dev.jsonl \
  --device cuda
```

The training receipt records `accelerator: "rocm"`, the HIP and PyTorch versions, and whether
fused AdamW was used. The portable AdamW path is selected on ROCm until the exact target has
been benchmarked.

Compare the pinned base model and tuned checkpoint on the same untouched test set:

```bash
uv run lfm25-embed evaluate LiquidAI/LFM2.5-Embedding-350M \
  data/splits/test.jsonl \
  --revision f35ae2c91d687658dbf1f2b449382f0b019b9808 \
  --output artifacts/base.json

uv run lfm25-embed evaluate models/lfm25-my-data \
  data/splits/test.jsonl \
  --output artifacts/tuned.json
```

## Weights & Biases

Tracking is optional. Authenticate once and select online mode:

```bash
uv run wandb login
uv run lfm25-embed train data/splits/train.jsonl \
  --config configs/cuda.toml \
  --validation-pairs data/splits/dev.jsonl \
  --wandb-mode online \
  --wandb-project my-embedding-project
```

Use `--wandb-mode offline` on disconnected machines, then run `wandb sync RUN_DIRECTORY`.
Training loss, learning rate, gradient norm, throughput, validation retrieval metrics, model
revision, and pair-file SHA-256 are recorded.

## Optuna sweep

The sweep searches learning rate, weight decay, warmup ratio, and contrastive temperature, and
can also search batch size. It selects by development MRR and never reads the test set:

```bash
uv run lfm25-embed sample data/splits/dev.jsonl \
  --output data/dev-sample.jsonl --per-source 250

uv run lfm25-embed sweep data/splits/train.jsonl data/dev-sample.jsonl \
  --config configs/cuda.toml \
  --output models/optuna-sweep \
  --trials 8 --steps-per-trial 250 \
  --device cuda \
  --wandb-mode online \
  --wandb-project my-embedding-project
```

Sampling keeps every relevance label for a selected query together. `--per-source` is therefore
a soft row cap: a single query with more linked positives than the cap is retained in full.

### Batch size is a quality hyperparameter

This trainer uses symmetric multi-positive InfoNCE over an in-batch score matrix, so the batch
size is the in-batch negative set. It changes the size of the contrastive denominator and
therefore interacts with temperature and learning rate: a learning-rate band measured at one
batch size does not transfer to another.

Search it explicitly with `--batch-sizes`:

```bash
uv run lfm25-embed sweep data/splits/train.jsonl data/dev-sample.jsonl \
  --config configs/cuda.toml \
  --output models/optuna-sweep-batch \
  --trials 24 --steps-per-trial 250 \
  --batch-sizes 32,128,512 \
  --device cuda \
  --wandb-mode offline
```

Batch size is also the main memory lever. Measured for this 350M model on a 24 GB RTX 3090 Ti at
max length 512, peak allocated memory grows about linearly with batch size: 2.99 GiB at batch
32, 7.65 GiB at 256, 13.08 GiB at 512, and 18.76 GiB at 768, with batch 1024 out of memory.
Larger batches also improve throughput per pair. Choose a batch size the host can hold, then let
the sweep tune the remaining parameters around it.

The persistent SQLite study and `sweep_summary.json` make selection reproducible. Non-winning
trial weights are removed after the study; their configurations, receipts, metrics, and W&B
runs remain.

## Export embeddings

Input:

```json
{"id":"doc-1","text":"The document text to encode."}
```

Command:

```bash
uv run lfm25-embed embed models/lfm25-my-data documents.jsonl \
  --output artifacts/embeddings.jsonl \
  --prompt-name document
```

Each output row contains the original ID and a normalized floating-point vector. Import that
JSONL into the vector store of your choice. Use `--prompt-name query` when embedding live search
queries; `document` is the default because bulk export normally builds the document index.

## Unsloth recipe for LFM3

LoRA runs can skip the trainer's own step loop. `deploy/colab_unsloth_lfm3_embed.py`
runs the recipe from Unsloth's Qwen3-Embedding notebook on LFM3-1.7B-Base:
`FastSentenceTransformer` loads the packaged model, `get_peft_model` adds LoRA, and
`SentenceTransformerTrainer` runs `MultipleNegativesRankingLoss` over mined hard
negatives with evaluation every few steps, Weights & Biases, best-checkpoint
selection and checkpoint resume. The optimizer, gradient accumulation, logging and
checkpointing come from `transformers` and `sentence-transformers`, not from
`training.py`.

Unsloth has no LFM3 entry. Its LFM2 support is a default LoRA target list keyed on
`model_type`, and LFM3 keeps LFM2's block layout while renaming the attention
output projection to `o_proj`. `lfm25_embedding_trainer.unsloth_lfm3.adapt_unsloth`
registers `lfm3` and names the nine projections to adapt: `q_proj`, `k_proj`,
`v_proj`, `o_proj`, the short convolution's `in_proj` and `out_proj`, and `w1`, `w2`,
`w3`. Without it Unsloth's Llama list adapts attention only and misses the
convolution blocks and the MLP. The script also passes that list explicitly and
refuses to continue if any projection received no adapter.

Two things about the installed stack matter. Unsloth's notebook pins
`transformers==4.57.6`, and LFM3's modeling code imports transformers 5 interfaces,
so the script keeps this project's pinned stack and adds Unsloth without
dependencies. Unsloth declares support only up to `transformers 5.18`; if it will
not import on the newer stack, the same recipe runs on `sentence-transformers` and
PEFT, and the result names the backend that ran.

Load the packaged layout, never the plain base checkpoint: Unsloth falls back to
mean pooling for a repository without `modules.json`, and this model needs
last-token pooling. The recipe's loss does not apply this project's identity mask,
so a mined negative that is a known positive for another query in the batch counts
as a negative; the masked loss in `training.py` remains the path where that matters.

Run it on a Colab L4 from this checkout:

```bash
python deploy/colab_unsloth_lfm3_run.py --session unsloth-lora16-neg3
```

The launcher opens the session, stages the repository and credentials, and starts
the recipe detached. Pass `--wait-job` and `--wait-session` to take the runtime
over from a job that is still running. Each stage prints one `STAGE` line, and the
result lands in `results/<group>/<arm>/result.json` on the private results
repository.

## Implementation notes

The model repository uses Sentence Transformers plus custom Transformers code. This project loads
the complete embedding package, trains its retrieval-initialized weights through its native CLS
pooling path, applies the checkpoint's query/document prompts on the correct sides, and saves all
Sentence Transformers metadata. It also copies Liquid's bidirectional modeling file into each
checkpoint so a local save remains reloadable.

Keep `model_revision` pinned to a reviewed Hugging Face commit because `trust_remote_code=True`
executes code from that revision. Version `0.4.0` requires Transformers 5.5 or newer after the
pinned checkpoint was live-verified on Transformers 5.14.1; this also avoids known model-loading
vulnerabilities in older Transformers releases.

In-batch documents are negatives. When several rows in one batch point to the same document,
all matching columns are treated as positives, avoiding false-negative gradients. Long or
variable-length data can cause late memory spikes; calibrate batch size against representative
long examples rather than only short smoke data.

## Licensing

The source code in this repository is dual-licensed under your choice of:

- [Apache License 2.0](LICENSE-APACHE), or
- [MIT License](LICENSE-MIT).

The LiquidAI model weights and remote model code are separate works and are currently published
under the **LFM Open License v1.0**. Review the model card and its license before downloading,
fine-tuning, or redistributing weights. Your datasets and resulting checkpoints may also have
independent obligations. This repository does not relicense model weights or training data.

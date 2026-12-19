<!-- openrabbit:review-template v1 -->
# Review rules for RESMP-DEV/lfm25-embedding-trainer

## What matters

- RESMP-DEV/lfm25-embedding-trainer is the source of truth for fine-tuning LiquidAI LFM2.5 Embedding models for dense retrieval on your own data.
- Training initializes from `LiquidAI/LFM2.5-Embedding-350M`, keeps the checkpoint's native CLS pooling and asymmetric `query: ` and `document: ` prompts, and L2-normalizes embeddings.
- Splits are deterministic and group-safe, keyed by `source` and `group_id` or `source_id`; never tune on the test set.
- Batch size is the in-batch negative set in symmetric multi-positive InfoNCE, so it is a quality hyperparameter that interacts with temperature and learning rate.
- `model_revision` stays pinned because `trust_remote_code=True` executes code from that revision, and version `0.4.0` requires Transformers 5.5 or newer.
- Training receipts, atomic progress files, dataset hashes, and pinned model revisions are part of the artifact contract.

## Blocking

- A change that initializes training from `LFM2.5-Encoder-350M`, replaces CLS pooling with mean pooling, or drops the asymmetric query and document prompts.
- A change that lets the sweep or sampler read the test set, or removes the group-safe split keyed by `source` and `group_id` or `source_id`.
- A change that unpins `model_revision` while `trust_remote_code=True` remains enabled.
- A change that stops recording the dataset hash, model revision, accelerator, or receipt fields in training output.
- A change that removes multi-positive in-batch handling so duplicate documents in one batch become false-negative gradients.

## Accepted

- Do not flag checkpoints produced by versions `0.1.x` and `0.2.x` as drop-in incompatible; `README.md` records that they initialized from the encoder with mean pooling and must be treated as a separate experiment.
- Do not flag PyTorch reporting ROCm devices as `cuda`; `README.md` records that `--device cuda` is the documented AMD path.

## Severity calibration

- **critical:** Silently invalid model results that would be promoted, such as a train and test leak or a wrong checkpoint presented as the embedding model.
- **high:** The retrieval contract is broken through wrong pooling, prompts, or split, or a saved checkpoint cannot be reloaded.
- **medium:** A missing test for a behavior change, a missing matched baseline, or a missing receipt field.
- **low:** Clarity and maintainability with no behavioral defect.

## Verification

- `uv run pytest -q` passes on the change.
- `uv run ruff check src tests`, `uv run ruff format src tests`, and `uv run ty check` pass.
- A focused test for behavior changes, with model-loading, loss, split, or metric assumptions explained in the PR.

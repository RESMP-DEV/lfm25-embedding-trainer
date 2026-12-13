#!/usr/bin/env python3
"""Train LFM3 as an embedding model with Unsloth's Colab embedding recipe.

Needs: ``colab`` staged files under /content/embed-hard (repo.tar.gz, hf_token,
wandb_key), the same as the sweep arm. Replaces, for LoRA runs: the trainer's
own optimizer step loop, gradient scaling, validation cadence, W&B logging,
checkpoint writing and the cross-session campaign loop.

The recipe is Unsloth's Qwen3-Embedding notebook, step for step:
``FastSentenceTransformer`` loads the model, ``get_peft_model`` adds LoRA, and
``SentenceTransformerTrainer`` runs ``MultipleNegativesRankingLoss`` with
evaluation every few steps, W&B and checkpoint resume. LFM3 is not in
Unsloth's model table, so ``lfm25_embedding_trainer.unsloth_lfm3`` adds it and
names the projections to adapt.

Unsloth's install cell pins ``transformers==4.57.6``. LFM3's modeling code
imports transformers 5 interfaces, so this script keeps the trainer's pinned
stack and adds Unsloth without dependencies. If Unsloth still will not load
on it, the same recipe runs on sentence-transformers and PEFT instead, and the
result names the backend that ran.

Each stage prints one ``STAGE <name> <json>`` line. A failing stage stops the
run with its traceback and still writes ``result.json``.
"""

from __future__ import annotations

import argparse
import json
import os
import pathlib
import subprocess
import sys
import tarfile
import time
import traceback
from datetime import datetime, timezone

ROOT = pathlib.Path("/content")
STAGED = ROOT / "embed-hard"
WORK = ROOT / "unsloth-lfm3"

PANEL = ("transformers", "unsloth", "unsloth_zoo", "peft", "trl", "torch", "accelerate", "datasets")


def stage(name: str, payload: dict) -> dict:
    print(f"STAGE {name} {json.dumps(payload, default=str)}", flush=True)
    return payload


def run(argv: list, check: bool = True) -> subprocess.CompletedProcess:
    print("+", " ".join(str(a) for a in argv)[:220], flush=True)
    return subprocess.run([str(a) for a in argv], check=check)


def pip_version(name: str) -> str | None:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(name)
    except PackageNotFoundError:
        return None


def versions() -> dict[str, str | None]:
    return {name: pip_version(name) for name in PANEL}


def install(repo: pathlib.Path, unsloth_ref: str) -> dict:
    python = sys.executable
    run([python, "-m", "pip", "install", "-q", "-e", f"{repo}[train]"])
    before = versions()
    # Unsloth goes in without dependencies, at the commit the LFM3 adaptation
    # was written against. Its declared ceiling is transformers 5.18 and this
    # stack is newer; resolving it normally also rewrites the whole VM. The
    # import stage decides whether that Unsloth can run here.
    # trl is Unsloth's own ceiling; the trainer's stack does not carry it.
    without_deps = ["unsloth_zoo", "trl==1.20.0"]
    run([python, "-m", "pip", "install", "-q", "--no-deps", "--upgrade", "unsloth_zoo"])
    run([python, "-m", "pip", "install", "-q", "--no-deps", "trl==1.20.0"], check=False)
    run(
        [
            python,
            "-m",
            "pip",
            "install",
            "-q",
            "--no-deps",
            f"unsloth @ git+https://github.com/unslothai/unsloth.git@{unsloth_ref}",
        ],
        check=False,
    )
    after = versions()
    moved = {name: (before[name], after[name]) for name in PANEL if before[name] != after[name]}
    if moved.get("transformers") or moved.get("torch"):
        raise RuntimeError(f"installing Unsloth moved the pinned stack: {moved}")
    return stage(
        "install",
        {
            "python": sys.version.split()[0],
            "executable": sys.executable,
            "unsloth_ref": unsloth_ref,
            "without_deps": without_deps,
            "unsloth_compile_disabled": os.environ.get("UNSLOTH_COMPILE_DISABLE") == "1",
            "versions": after,
        },
    )


def training_rows(path: pathlib.Path, negatives: int) -> tuple[list[dict], int]:
    """Rows in the loss's column layout: ``anchor``, ``positive``, ``negative_1..N``.

    Rows with fewer mined negatives than ``negatives`` are dropped and counted.
    """
    from lfm25_embedding_trainer.training import read_negative_texts

    rows: list[dict] = []
    dropped = 0
    with path.open(encoding="utf-8") as handle:
        for line in handle:
            row = json.loads(line)
            found = read_negative_texts(row)[:negatives]
            if len(found) < negatives:
                dropped += 1
                continue
            mined = {f"negative_{index + 1}": text for index, text in enumerate(found)}
            rows.append({"anchor": row["query"], "positive": row["positive"], **mined})
    if not rows:
        raise ValueError(f"no row in {path} has {negatives} mined negatives")
    return rows, dropped


def prompt_map(negatives: int) -> dict[str, str]:
    """Which of the packaged model's prompts each column uses."""
    columns = {"anchor": "query", "positive": "document"}
    columns.update({f"negative_{index + 1}": "document" for index in range(negatives)})
    return columns


def float_metrics(metrics: dict) -> dict[str, float]:
    """The scalar metrics only; reports also carry definitions and nested tables."""
    return {
        name: float(value)
        for name, value in metrics.items()
        if isinstance(value, (int, float)) and not isinstance(value, bool)
    }


class _SentenceEncoder:
    def __init__(self, model, batch_size: int) -> None:
        self.model = model
        self.batch_size = batch_size

    def encode(self, texts, max_length: int = 512, prompt_name: str = "document"):
        import numpy as np

        return np.asarray(
            self.model.encode(
                list(texts),
                prompt_name=prompt_name,
                batch_size=self.batch_size,
                convert_to_numpy=True,
                show_progress_bar=False,
            )
        )


class RetrievalEvaluator:
    """Score dev queries against their candidate pool; MRR is the selection metric."""

    primary_metric = "mrr"

    def __init__(self, pairs_path: pathlib.Path, batch_size: int) -> None:
        self.pairs_path = pairs_path
        self.batch_size = batch_size

    # Sentence Transformers wraps evaluators in a SequentialEvaluator that
    # iterates them; a bare callable fails there as "not iterable".
    def __iter__(self):
        yield self

    def __len__(self) -> int:
        return 1

    def __call__(self, model, output_path=None, epoch=-1, steps=-1, **_) -> dict[str, float]:
        from lfm25_embedding_trainer.evaluation import evaluate_retrieval

        report = evaluate_retrieval(_SentenceEncoder(model, self.batch_size), self.pairs_path)
        # The report keeps its scores in a table under "metrics", beside
        # definitions, the dataset summary and the per-source breakdown.
        table = report.get("metrics")
        return float_metrics(table if isinstance(table, dict) else report)


def training_arguments(
    output_dir: pathlib.Path,
    *,
    arm,
    steps,
    batch,
    accum,
    lr,
    validate_every,
    prompts,
    load_best: bool,
):
    from sentence_transformers import SentenceTransformerTrainingArguments
    from sentence_transformers.training_args import BatchSamplers

    return SentenceTransformerTrainingArguments(
        output_dir=str(output_dir),
        run_name=arm,
        max_steps=steps,
        per_device_train_batch_size=batch,
        gradient_accumulation_steps=accum,
        learning_rate=lr,
        warmup_ratio=0.1,
        weight_decay=0.1,
        bf16=True,
        logging_steps=1,
        # Checkpointing is switched on at the model before the trainer runs.
        # transformers 5.24's Trainer calls gradient_checkpointing_enable with
        # every_n_layers and offload, which the Sentence Transformers model
        # does not accept (TypeError on both backends).
        gradient_checkpointing=False,
        eval_strategy="steps",
        eval_steps=validate_every,
        save_strategy="steps",
        save_steps=validate_every,
        save_total_limit=2,
        # Plain sentence-transformers saves a checkpoint without the adapter
        # tensors and then fails to load it. Unsloth patches that save and load.
        load_best_model_at_end=load_best,
        metric_for_best_model="eval_mrr",
        greater_is_better=True,
        report_to=["wandb"],
        batch_sampler=BatchSamplers.NO_DUPLICATES,
        prompts=prompts,
        seed=42,
    )


def package_base(repo: pathlib.Path) -> pathlib.Path:
    """Wrap the base checkpoint in the Sentence Transformers layout with last-token pooling.

    Unsloth's loader falls back to mean pooling for a repository without
    ``modules.json``, so the packaged layout is what keeps pooling correct.
    """
    from huggingface_hub import snapshot_download

    packaged = ROOT / "LFM3-1.7B-Base-st"
    if not (packaged / "modules.json").is_file():
        run(
            [
                sys.executable,
                repo / "scripts/package_lfm3_st.py",
                snapshot_download("LiquidAI/LFM3-1.7B-Base"),
                packaged,
                "2048",
                "--force",
            ]
        )
    return packaged


PROBE = """
import json, sys
import unsloth  # patches transformers on import
from unsloth.models import llama
from lfm25_embedding_trainer.unsloth_lfm3 import adapt_unsloth
print("PROBE " + json.dumps(adapt_unsloth(llama)))
"""


def choose_backend(preferred: str) -> str:
    """``unsloth`` when it imports and accepts the LFM3 adaptation, else ``sentence-transformers``.

    The probe runs in a child process. ``import unsloth`` patches
    ``transformers.Trainer`` before it finishes, so an import that fails
    halfway leaves a patch whose helper is never defined; one run lost its
    fallback to exactly that. The recipe is the same on both backends: LoRA on
    the LFM3 projections, then the Sentence Transformers trainer.
    """
    if preferred == "sentence-transformers":
        return preferred
    probe = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True)
    line = next((item for item in probe.stdout.splitlines() if item.startswith("PROBE ")), "")
    if probe.returncode == 0 and line:
        stage("backend", {"backend": "unsloth", "adaptation": json.loads(line[6:])})
        return "unsloth"
    if preferred == "unsloth":
        raise RuntimeError(f"Unsloth did not load: {probe.stderr[-600:]}")
    reason = next(
        (
            item
            for item in reversed(probe.stderr.splitlines())
            if item.strip() and "Warning" not in item
        ),
        probe.stderr[-300:],
    )
    stage("backend", {"backend": "sentence-transformers", "unsloth_unavailable": reason[-400:]})
    return "sentence-transformers"


def load(packaged: pathlib.Path, max_length: int, backend: str, use_kernels: bool):
    # The trainer loads LFM3 with use_kernels=False; transformers 5.26 defaults
    # it to True and tries to fetch a kernel. Passing it keeps runs comparable.
    # use_kernels is a config field: both loaders forward ``config_kwargs`` to it.
    config_kwargs = {"use_kernels": use_kernels}
    if backend == "unsloth":
        from unsloth import FastSentenceTransformer

        model = FastSentenceTransformer.from_pretrained(
            str(packaged),
            max_seq_length=max_length,
            load_in_16bit=True,
            full_finetuning=False,
            trust_remote_code=False,
            config_kwargs=config_kwargs,
        )
    else:
        from sentence_transformers import SentenceTransformer

        model = SentenceTransformer(
            str(packaged), trust_remote_code=False, config_kwargs=config_kwargs
        )
        model.max_seq_length = max_length
    transformer = model[0].auto_model
    stage(
        "load",
        {
            "class": type(model).__name__,
            "transformer_class": type(transformer).__name__,
            "model_type": getattr(transformer.config, "model_type", None),
            "pooling": model[1].get_config_dict() if hasattr(model[1], "get_config_dict") else None,
            "prompts": sorted(getattr(model, "prompts", {}) or {}),
            "max_seq_length": model.max_seq_length,
            "use_kernels": use_kernels,
        },
    )
    return model


def add_lora(model, rank: int, backend: str, gradient_checkpointing: bool = False):
    """Attach LoRA to every LFM3 projection and prove each one received an adapter."""
    from peft.tuners.tuners_utils import BaseTunerLayer

    from lfm25_embedding_trainer.unsloth_lfm3 import (
        LFM3_LORA_TARGET_MODULES,
        adapted_modules,
        target_coverage,
    )

    targets = list(LFM3_LORA_TARGET_MODULES)
    coverage = target_coverage(model.named_modules(), targets)
    if coverage["missing"]:
        raise RuntimeError(f"the model has no module named {coverage['missing']}")
    if backend == "unsloth":
        from unsloth import FastSentenceTransformer

        model = FastSentenceTransformer.get_peft_model(
            model,
            r=rank,
            lora_alpha=2 * rank,
            target_modules=targets,
            lora_dropout=0.0,
            bias="none",
            random_state=42,
            use_gradient_checkpointing=gradient_checkpointing,
            task_type="FEATURE_EXTRACTION",
        )
    else:
        from peft import LoraConfig, get_peft_model

        model[0].auto_model = get_peft_model(
            model[0].auto_model,
            LoraConfig(
                r=rank,
                lora_alpha=2 * rank,
                target_modules=targets,
                lora_dropout=0.0,
                bias="none",
                task_type="FEATURE_EXTRACTION",
            ),
        )
        if gradient_checkpointing:
            # Checkpointed blocks see inputs that do not require a gradient
            # unless the embedding output is marked; PEFT's adapters would
            # otherwise train nothing without an error.
            model[0].auto_model.enable_input_require_grads()
    adapted = adapted_modules(model.named_modules(), BaseTunerLayer)
    unadapted = [name for name in targets if not adapted.get(name)]
    if unadapted:
        raise RuntimeError(f"LoRA was not attached to {unadapted}; attached: {adapted}")
    trainable = sum(
        parameter.numel() for parameter in model.parameters() if parameter.requires_grad
    )
    total = sum(parameter.numel() for parameter in model.parameters())
    stage(
        "lora",
        {
            "rank": rank,
            "alpha": 2 * rank,
            "backend": backend,
            "modules_on_model": coverage["counts"],
            "modules_adapted": adapted,
            "trainable_parameters": trainable,
            "total_parameters": total,
        },
    )
    return model


def stage_datasets(args, out: pathlib.Path):
    """Training rows, a small loss-evaluation set, and the dev slice the evaluator scores."""
    from datasets import Dataset
    from huggingface_hub import hf_hub_download

    mined = pathlib.Path(
        hf_hub_download(args.resume_repo, "mined/train.mined.128000r.jsonl", repo_type="model")
    )
    needed = args.steps * args.batch * args.accum * 2
    rows, dropped = training_rows(mined, args.max_negatives)
    if len(rows) < needed + args.eval_rows:
        raise RuntimeError(
            f"{len(rows)} usable rows cannot cover {needed} training rows "
            f"and {args.eval_rows} evaluation rows"
        )
    train = Dataset.from_list(rows[:needed])
    # The trainer evaluates only when it has an evaluation dataset; these rows
    # sit past everything the run trains on, so the reported loss is held out.
    evaluation = Dataset.from_list(rows[needed : needed + args.eval_rows])
    dev = pathlib.Path(hf_hub_download(args.dataset_repo, "dev.jsonl", repo_type="dataset"))
    lines = dev.read_text(encoding="utf-8").splitlines()
    stride = max(1, len(lines) // args.validation_rows)
    validation = out / f"validation-{args.validation_rows}.jsonl"
    validation.write_text(
        "\n".join(lines[::stride][: args.validation_rows]) + "\n", encoding="utf-8"
    )
    stage(
        "datasets",
        {
            "train_rows": len(train),
            "eval_rows": len(evaluation),
            "validation_rows": min(args.validation_rows, len(lines[::stride])),
            "dev_rows": len(lines),
            "rows_dropped_for_few_negatives": dropped,
            "negatives_per_row": args.max_negatives,
        },
    )
    return train, evaluation, validation


def train(
    model,
    args,
    out: pathlib.Path,
    train_set,
    evaluation_set,
    validation: pathlib.Path,
    backend: str,
):
    import torch
    from sentence_transformers import SentenceTransformerTrainer, losses
    from transformers import EarlyStoppingCallback

    # scale 20 is temperature 0.05, the value the trainer's own runs used. The
    # loss is one-directional: anchors pick their positive out of the batch's
    # positives and the mined negatives.
    if args.gradient_checkpointing:
        # A step is 8 rows by 5 texts, about 20,000 tokens: without
        # checkpointing it does not fit a 22 GiB L4 (22.00 GiB in use, OOM).
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    loss = losses.MultipleNegativesRankingLoss(model, scale=20.0)
    arguments = training_arguments(
        out / "trainer",
        arm=args.arm,
        steps=args.steps,
        batch=args.batch,
        accum=args.accum,
        lr=args.lr,
        validate_every=args.validate_every,
        prompts=prompt_map(args.max_negatives),
        load_best=backend == "unsloth",
    )
    trainer = SentenceTransformerTrainer(
        model=model,
        args=arguments,
        train_dataset=train_set,
        eval_dataset=evaluation_set,
        loss=loss,
        evaluator=RetrievalEvaluator(validation, args.eval_batch),
        callbacks=[EarlyStoppingCallback(early_stopping_patience=3, early_stopping_threshold=0.0)],
    )
    baseline = float_metrics(trainer.evaluate())
    stage("baseline", baseline)
    torch.cuda.reset_peak_memory_stats()
    stats = trainer.train()
    trained = float_metrics(trainer.evaluate())
    peak_mib = torch.cuda.max_memory_allocated() / 1024**2
    result = {
        "baseline": baseline,
        "trained": trained,
        "train_runtime_s": stats.metrics.get("train_runtime"),
        "seconds_per_step": stats.metrics.get("train_runtime", 0) / max(1, args.steps),
        "peak_allocated_mib": round(peak_mib, 1),
        "peak_reserved_mib": round(torch.cuda.max_memory_reserved() / 1024**2, 1),
        "log_history": [
            {key: value for key, value in entry.items() if isinstance(value, (int, float))}
            for entry in trainer.state.log_history
        ],
    }
    if args.resume_check:
        # The same output directory now continues past its finished run: the
        # trainer must pick up its last checkpoint instead of starting at step 1.
        trainer.args.max_steps = args.steps * 2
        resumed = trainer.train(resume_from_checkpoint=True)
        result["resume"] = {
            "reached_step": trainer.state.global_step,
            "expected_step": args.steps * 2,
            "train_runtime_s": resumed.metrics.get("train_runtime"),
            "seconds_per_step_after_resume": resumed.metrics.get("train_runtime", 0)
            / max(1, args.steps),
            "ok": trainer.state.global_step == args.steps * 2,
        }
    return stage("train", result)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--arm", default="unsloth-lora16-neg3-b8a4")
    parser.add_argument("--batch", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--eval-batch", type=int, default=64)
    parser.add_argument("--lora-r", type=int, default=16)
    parser.add_argument("--max-negatives", type=int, default=3)
    parser.add_argument("--lr", type=float, default=1.224e-4)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--steps", type=int, default=8)
    parser.add_argument("--validate-every", type=int, default=8)
    # The same stride-sampled 2,000-row dev slice the hand-rolled arms score.
    parser.add_argument("--validation-rows", type=int, default=2000)
    parser.add_argument("--eval-rows", type=int, default=32)
    parser.add_argument(
        "--use-kernels",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="let transformers fetch LFM3's kernels; off matches the trainer",
    )
    parser.add_argument("--dataset-repo", default="RESMP-DEV/lfm3-embed-mix-v3")
    parser.add_argument("--resume-repo", default="RESMP-DEV/LFM3-1.7B-Embed-colab")
    parser.add_argument("--results-repo", default="RESMP-DEV/lfm3-embed-sweep")
    parser.add_argument("--wandb-group", default="lfm3-embed-unsloth-v1")
    parser.add_argument("--wandb-project", default="lfm3-embed-sweep")
    parser.add_argument("--stages", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument(
        "--gradient-checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="checkpoint activations; off matches the notebook's default "
        "and does not fit this step on an L4",
    )
    parser.add_argument(
        "--unsloth-no-compile",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="set Unsloth's own UNSLOTH_COMPILE_DISABLE: its compiled first step "
        "ran out of memory on a 22 GiB L4",
    )
    parser.add_argument(
        "--unsloth-ref",
        default="1e0539b1e7bb0f17edf530c863d20af26b2ce6b4",
        help="unsloth commit to adapt; the default is the one the adaptation was written against",
    )
    parser.add_argument(
        "--backend",
        choices=["auto", "unsloth", "sentence-transformers"],
        default="auto",
        help="auto uses Unsloth and falls back to the same recipe on sentence-transformers",
    )
    parser.add_argument(
        "--resume-check",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="continue the finished run from its checkpoint for the same number of steps",
    )
    return parser.parse_args(argv)


def write_result(out: pathlib.Path, payload: dict, args) -> None:
    payload = dict(payload)
    payload["recorded_at"] = datetime.now(timezone.utc).isoformat()  # noqa: UP017
    folder = out / "payload"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "result.json").write_text(
        json.dumps(payload, indent=2, default=str), encoding="utf-8"
    )
    print("ARM-RESULT", json.dumps({key: payload.get(key) for key in ("arm", "rc")}), flush=True)
    try:
        from huggingface_hub import HfApi

        api = HfApi()
        api.create_repo(args.results_repo, repo_type="model", private=True, exist_ok=True)
        api.upload_folder(
            repo_id=args.results_repo,
            folder_path=str(folder),
            path_in_repo=f"results/{args.wandb_group}/{args.arm}",
            commit_message=f"{args.arm}: rc {payload.get('rc')}",
        )
        print("RESULT-PUSHED", f"results/{args.wandb_group}/{args.arm}", flush=True)
    except Exception as error:  # the run's evidence still exists on the VM
        print(f"RESULT-PUSH-FAILED {type(error).__name__}: {error}", flush=True)


def retry_without_unsloth(args, code: int) -> int:
    """Run the recipe again on sentence-transformers when the Unsloth backend failed.

    The failed run keeps its own result as the record of why Unsloth did not
    work on this stack; the retry writes beside it under a ``-st`` arm.
    """
    result = WORK / args.arm / "payload" / "result.json"
    try:
        backend = json.loads(result.read_text(encoding="utf-8")).get("backend")
    except (OSError, ValueError):
        backend = None
    if args.backend != "auto" or backend != "unsloth":
        return code
    stage("retry", {"backend": "sentence-transformers", "after": args.arm})
    retried = [arg.replace(f"--arm={args.arm}", f"--arm={args.arm}-st") for arg in sys.argv[1:]]
    return subprocess.run(
        [sys.executable, __file__, *retried, "--backend", "sentence-transformers", "--stages"]
    ).returncode


def main(argv=None) -> int:
    args = parse_args(argv)
    # The job runner's interpreter and ``sys.executable`` are not always the
    # same Python on a Colab VM: the hand-rolled arm ran its trainer through
    # ``sys.executable`` on a Python that has ``datetime.UTC`` and then crashed
    # in its own process, which did not. Packages are installed for
    # ``sys.executable``, so the stages run there too, and imports stay honest.
    if not args.stages and sys.executable and pathlib.Path(sys.executable).is_file():
        code = subprocess.run(
            [sys.executable, __file__, *(sys.argv[1:] if argv is None else argv), "--stages"]
        ).returncode
        return retry_without_unsloth(args, code) if code else code
        return subprocess.run(
            [sys.executable, __file__, *(sys.argv[1:] if argv is None else argv), "--stages"]
        ).returncode
    out = WORK / args.arm
    out.mkdir(parents=True, exist_ok=True)
    for staged in ("hf_token", "wandb_key", "repo.tar.gz"):
        if not (STAGED / staged).is_file():
            raise FileNotFoundError(f"stage {staged} under {STAGED} before running this script")
    os.environ["HF_TOKEN"] = (STAGED / "hf_token").read_text().strip()
    os.environ["WANDB_API_KEY"] = (STAGED / "wandb_key").read_text().strip()
    os.environ["WANDB_PROJECT"] = args.wandb_project
    os.environ["WANDB_RUN_GROUP"] = args.wandb_group
    os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"
    with tarfile.open(STAGED / "repo.tar.gz") as archive:
        archive.extractall(ROOT / "repo")
    # Import the trainer from the extracted source: an editable install was
    # present in one VM session and not importable in the next.
    sys.path.insert(0, str(ROOT / "repo" / "src"))
    started = time.monotonic()
    result: dict = {"arm": args.arm, "group": args.wandb_group, "rc": 1}
    # Unsloth reads this at import, so it is set before any stage touches it.
    if args.unsloth_no_compile:
        os.environ["UNSLOTH_COMPILE_DISABLE"] = "1"
    try:
        result["install"] = install(ROOT / "repo", args.unsloth_ref)
        packaged = package_base(ROOT / "repo")
        backend = choose_backend(args.backend)
        try:
            model = load(packaged, args.max_length, backend, args.use_kernels)
        except Exception as error:
            if args.backend != "auto":
                raise
            stage(
                "backend",
                {
                    "backend": "sentence-transformers",
                    "unsloth_load_failed": f"{type(error).__name__}: {error}",
                },
            )
            backend = "sentence-transformers"
            model = load(packaged, args.max_length, backend, args.use_kernels)
        model = add_lora(model, args.lora_r, backend, args.gradient_checkpointing)
        result["lora_r"] = args.lora_r
        result["backend"] = backend
        train_set, evaluation_set, validation = stage_datasets(args, out)
        result.update(train(model, args, out, train_set, evaluation_set, validation, backend))
        result["rc"] = 0
    except Exception as error:
        result["error"] = f"{type(error).__name__}: {error}"
        result["traceback"] = traceback.format_exc()[-4000:]
        print(result["traceback"], file=sys.stderr, flush=True)
    finally:
        try:
            import wandb

            if wandb.run is not None:
                result["wandb_run"] = wandb.run.id
                wandb.run.summary.update({"rc": result["rc"]})
                wandb.finish()
        except Exception:  # logging state never decides the run's verdict
            pass
    result["elapsed_s"] = round(time.monotonic() - started, 1)
    write_result(out, result, args)
    return result["rc"]


if __name__ == "__main__":
    raise SystemExit(main())

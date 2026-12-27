#!/usr/bin/env python3
"""GLUE fine-tuning and dev-set evaluation for Stage 1 hyperbolic ALBert exports.

The standard BERT GLUE recipe (the NVIDIA-BERT ``run_glue.py`` behind the hyperbolic-BERT
tables) applied to the hyperbolic ALBert family. One invocation runs one (task, learning rate,
seed) cell on one GPU; ``scripts/glue_sweep.py`` runs the whole grid and
``scripts/aggregate_glue.py`` reports mean +/- std over seeds at the best learning rate.

* loads a Stage 1 export directory (``config.json`` + ``pytorch_model.bin`` [+ tokenizer]) into
  ``ALBertForSequenceClassification``, optionally checking it against a named model profile
  (``--model_profile``) so a checkpoint cannot be evaluated under the wrong architecture;
* fine-tunes with AdamW, linear warmup then linear decay, gradient clipping and BF16 autocast;
* evaluates on the dev split(s) at the end of every epoch, recording ``final_result`` -- the
  end-of-training score, which is what the reported tables aggregate -- and ``best_result``,
  the max over evaluations, for reference only;
* writes ``results.json`` (atomically, after every evaluation) and ``run.log`` to --output_dir.

Example::

    python run_glue.py --checkpoint checkpoints/h756-lresnet \\
        --model_profile h756-lresnet --task rte --learning_rate 2e-5 --seed 0 \\
        --output_dir glue/h756-lresnet/cells/rte/lr2e-5_seed0

Utility modes that need no GPU: ``--prepare_data`` downloads every GLUE task (and the fallback
tokenizer) into the HF caches; ``--validate_only`` checks a checkpoint against its profile.
"""

import argparse
import json
import logging
import math
import os
import random
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from datasets import load_dataset
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import f1_score, matthews_corrcoef
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, DataCollatorWithPadding, get_linear_schedule_with_warmup

REPO_ROOT = Path(__file__).resolve().parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

# Namespaced parquet repo: the bare "glue" id is rejected by datasets>=4 and the namespaced one
# also works with the datasets 2.x pinned in requirements.txt.
GLUE_DATASET = "nyu-mll/glue"
FALLBACK_TOKENIZER = "bert-base-uncased"
DEFAULT_INITIALIZER_RANGE = 0.02


# --------------------------------------------------------------------------------------------
# GLUE tasks
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class TaskSpec:
    name: str
    text_keys: Tuple[str, Optional[str]]
    num_labels: int
    primary_metric: str
    metric_label: str
    eval_splits: Tuple[str, ...] = ("validation",)

    @property
    def is_regression(self) -> bool:
        return self.num_labels == 1


TASKS: Dict[str, TaskSpec] = {
    "cola": TaskSpec("cola", ("sentence", None), 2, "mcc", "MCC"),
    "sst2": TaskSpec("sst2", ("sentence", None), 2, "acc", "Acc"),
    "mrpc": TaskSpec("mrpc", ("sentence1", "sentence2"), 2, "acc_and_f1", "Acc/F1"),
    "stsb": TaskSpec("stsb", ("sentence1", "sentence2"), 1, "spearman_and_pearson", "Pear/Spear"),
    "qqp": TaskSpec("qqp", ("question1", "question2"), 2, "acc_and_f1", "Acc/F1"),
    "qnli": TaskSpec("qnli", ("question", "sentence"), 2, "acc", "Acc"),
    "rte": TaskSpec("rte", ("sentence1", "sentence2"), 2, "acc", "Acc"),
    "mnli": TaskSpec(
        "mnli",
        ("premise", "hypothesis"),
        3,
        "acc",
        "Acc(m)",
        ("validation_matched", "validation_mismatched"),
    ),
}
TASK_ORDER: Tuple[str, ...] = ("cola", "sst2", "mrpc", "stsb", "qqp", "qnli", "rte", "mnli")
# Spellings used by the reference repo's data layout and scripts.
TASK_ALIASES = {"sst-2": "sst2", "sts-b": "stsb", "mnli-m": "mnli", "mnli_matched": "mnli"}


def resolve_task(name: str) -> TaskSpec:
    key = TASK_ALIASES.get(name.lower(), name.lower())
    if key not in TASKS:
        raise ValueError(f"Unknown GLUE task {name!r}; expected one of {sorted(TASKS)}")
    return TASKS[key]


# --------------------------------------------------------------------------------------------
# The Stage 1 models this evaluation targets
# --------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class ModelProfile:
    """Architecture contract of one Stage 1 recipe, used to gate which checkpoint may be loaded."""

    name: str
    stage1_config: str  # repo-relative path of the Stage 1 recipe
    hidden_size: int
    residual_type: str
    initializer_range: float


MODEL_PROFILES: Dict[str, ModelProfile] = {
    profile.name: profile
    for profile in (
        ModelProfile(
            name="h756-lresnet",
            stage1_config="configs/stage1/h756-lresnet.yaml",
            hidden_size=756,
            residual_type="lresnet",
            initializer_range=0.02,
        ),
        ModelProfile(
            name="h756-tangentattnres",
            stage1_config="configs/stage1/h756-tangentattnres.yaml",
            hidden_size=756,
            residual_type="tangent_attn_res",
            initializer_range=0.02,
        ),
        ModelProfile(
            name="h1512-lresnet",
            stage1_config="configs/stage1/h1512-lresnet.yaml",
            hidden_size=1512,
            residual_type="lresnet",
            initializer_range=0.01414213562373095,
        ),
        ModelProfile(
            name="h1512-tangentattnres",
            stage1_config="configs/stage1/h1512-tangentattnres.yaml",
            hidden_size=1512,
            residual_type="tangent_attn_res",
            initializer_range=0.01414213562373095,
        ),
    )
}

# Shape facts shared by every profile (BERT-base depth/heads, BERT vocabulary, Stage 1 context).
BASE_CHECKPOINT_CONTRACT = {
    "num_hidden_layers": 12,
    "num_attention_heads": 12,
    "vocab_size": 30522,
    "max_position_embeddings": 2048,
}


def checkpoint_config_mismatches(config: dict, profile: ModelProfile) -> Dict[str, dict]:
    """Compare an export's config.json against a profile; an empty dict means it matches."""
    expected = {
        **BASE_CHECKPOINT_CONTRACT,
        "hidden_size": profile.hidden_size,
        "residual_type": profile.residual_type,
        "initializer_range": profile.initializer_range,
    }
    mismatches = {}
    for key, want in expected.items():
        got = config.get(key, DEFAULT_INITIALIZER_RANGE if key == "initializer_range" else None)
        if key == "initializer_range":
            ok = got is not None and math.isclose(float(got), float(want), rel_tol=1e-9, abs_tol=1e-12)
        else:
            ok = got == want
        if not ok:
            mismatches[key] = {"expected": want, "actual": got}
    return mismatches


def inspect_checkpoint(checkpoint: Path, profile: Optional[ModelProfile]) -> dict:
    """Read an export directory's config.json, check files exist, and enforce the profile."""
    config_path = checkpoint / "config.json"
    if not config_path.is_file():
        raise FileNotFoundError(f"Checkpoint export has no config.json: {checkpoint}")
    if not any((checkpoint / name).is_file() for name in ("pytorch_model.bin", "model.safetensors")):
        raise FileNotFoundError(f"Checkpoint export has no pytorch_model.bin / model.safetensors: {checkpoint}")

    config = json.loads(config_path.read_text())
    report = {
        "checkpoint": str(checkpoint),
        "export_name": checkpoint.name,
        "architectures": config.get("architectures"),
        "torch_dtype": config.get("torch_dtype"),
        "hidden_size": config.get("hidden_size"),
        "num_hidden_layers": config.get("num_hidden_layers"),
        "num_attention_heads": config.get("num_attention_heads"),
        "vocab_size": config.get("vocab_size"),
        "max_position_embeddings": config.get("max_position_embeddings"),
        "residual_type": config.get("residual_type"),
        "initializer_range": config.get("initializer_range", DEFAULT_INITIALIZER_RANGE),
        "has_tokenizer": (checkpoint / "tokenizer_config.json").is_file(),
        "model_profile": None,
    }
    if profile is not None:
        mismatches = checkpoint_config_mismatches(config, profile)
        if mismatches:
            raise ValueError(
                f"Checkpoint {checkpoint} does not match model profile {profile.name!r}: "
                f"{json.dumps(mismatches, sort_keys=True)}"
            )
        report["model_profile"] = profile.name
        report["profile_stage1_config"] = profile.stage1_config
    return report


# --------------------------------------------------------------------------------------------
# Checkpoint loading
# --------------------------------------------------------------------------------------------
def load_export_state_dict(checkpoint: Path) -> Dict[str, torch.Tensor]:
    weights = checkpoint / "pytorch_model.bin"
    if weights.is_file():
        try:
            state = torch.load(weights, map_location="cpu", weights_only=True)
        except Exception:  # noqa: BLE001 - older torch, or a wrapped checkpoint
            state = torch.load(weights, map_location="cpu")
        if isinstance(state, dict) and "state_dict" in state and isinstance(state["state_dict"], dict):
            state = state["state_dict"]
        return state
    safetensors = checkpoint / "model.safetensors"
    if safetensors.is_file():
        from safetensors.torch import load_file

        return load_file(str(safetensors), device="cpu")
    raise FileNotFoundError(f"No weights found in {checkpoint}")


def classify_load_report(missing: Sequence[str], unexpected: Sequence[str]) -> Tuple[List[str], List[str]]:
    """Split load_state_dict's report into the expected and the unacceptable differences.

    Loading an ALBertForPreTraining export into ALBertForSequenceClassification legitimately
    misses every ``classifier.*`` tensor (new head) and ignores ``head.*`` / ``decoder.*`` (the
    MLM transform and vocabulary MLR). Anything else means the trunk did not load.
    """
    bad_missing = [key for key in missing if not key.startswith("classifier.")]
    bad_unexpected = [key for key in unexpected if not (key.startswith("head.") or key.startswith("decoder."))]
    return bad_missing, bad_unexpected


def resolve_attn_implementation(requested: str, device: torch.device) -> str:
    """'auto' -> FlashAttention-2 (what the models were trained with) when usable, else SDPA."""
    if requested != "auto":
        return requested
    if device.type == "cuda":
        try:
            import flash_attn  # noqa: F401

            return "flash_attention_2"
        except ImportError:
            pass
    return "sdpa"


def build_model(checkpoint: Path, spec: TaskSpec, attn_implementation: str, logger: logging.Logger):
    """Construct ALBertForSequenceClassification from a Stage 1 export (trunk pretrained, head new)."""
    from hyprag.models import ALBertConfig, ALBertForSequenceClassification

    config = ALBertConfig.from_pretrained(str(checkpoint))
    config.attn_implementation = attn_implementation
    config.num_labels = spec.num_labels
    config.problem_type = "regression" if spec.is_regression else "single_label_classification"
    model = ALBertForSequenceClassification(config)

    state = load_export_state_dict(checkpoint)
    for name, tensor in state.items():
        if tensor.is_floating_point() and not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite tensor in export: {name}")
    result = model.load_state_dict(state, strict=False)
    bad_missing, bad_unexpected = classify_load_report(result.missing_keys, result.unexpected_keys)
    if bad_missing or bad_unexpected:
        raise RuntimeError(
            "Stage 1 export did not load cleanly into ALBertForSequenceClassification: "
            f"missing={bad_missing[:10]} unexpected={bad_unexpected[:10]}"
        )
    # FP32 master weights regardless of the export dtype (DeepSpeed BF16 exports are bf16).
    model.float()

    load_report = {
        "export_tensors": len(state),
        "export_dtypes": sorted({str(tensor.dtype) for tensor in state.values()}),
        "missing_keys": sorted(result.missing_keys),
        "unexpected_keys": sorted(result.unexpected_keys),
    }
    logger.info(
        "loaded %d export tensors (dtypes=%s); %d new head tensors; ignored %d MLM tensors",
        len(state) - len(result.unexpected_keys),
        load_report["export_dtypes"],
        len(result.missing_keys),
        len(result.unexpected_keys),
    )
    return model, config, load_report


def load_tokenizer(checkpoint: Path, override: Optional[str], logger: logging.Logger):
    candidates = [override] if override else [str(checkpoint), FALLBACK_TOKENIZER]
    last_error = None
    for candidate in candidates:
        try:
            tokenizer = AutoTokenizer.from_pretrained(candidate)
        except Exception as exc:  # noqa: BLE001
            last_error = exc
            logger.warning("tokenizer not loadable from %s (%s)", candidate, exc)
            continue
        logger.info("tokenizer: %s", candidate)
        return tokenizer, candidate
    raise RuntimeError(f"Could not load a tokenizer from {candidates}: {last_error}")


# --------------------------------------------------------------------------------------------
# Data
# --------------------------------------------------------------------------------------------
def build_datasets(
    spec: TaskSpec,
    tokenizer,
    max_seq_length: int,
    use_token_type_ids: bool,
    cache_dir: Optional[str] = None,
    max_train_samples: Optional[int] = None,
    max_eval_samples: Optional[int] = None,
):
    """Tokenize the GLUE train split and every dev split of ``spec`` (dynamic padding later)."""
    raw = load_dataset(GLUE_DATASET, spec.name, cache_dir=cache_dir)
    key1, key2 = spec.text_keys

    def preprocess(examples):
        texts = (examples[key1],) if key2 is None else (examples[key1], examples[key2])
        encoded = tokenizer(
            *texts,
            truncation=True,
            max_length=max_seq_length,
            return_token_type_ids=use_token_type_ids,
        )
        labels = examples["label"]
        encoded["labels"] = [float(label) for label in labels] if spec.is_regression else [int(label) for label in labels]
        return encoded

    def prepare(split: str, limit: Optional[int]):
        dataset = raw[split]
        if limit is not None and limit < len(dataset):
            dataset = dataset.select(range(limit))
        return dataset.map(
            preprocess,
            batched=True,
            remove_columns=dataset.column_names,
            desc=f"tokenize {spec.name}/{split}",
        )

    train = prepare("train", max_train_samples)
    evals = {split: prepare(split, max_eval_samples) for split in spec.eval_splits}
    return train, evals


# --------------------------------------------------------------------------------------------
# Metrics (same definitions and keys as the reference run_glue.py)
# --------------------------------------------------------------------------------------------
def _finite(value) -> Optional[float]:
    value = float(value)
    return value if math.isfinite(value) else None


def simple_accuracy(preds: np.ndarray, labels: np.ndarray) -> float:
    return float((preds == labels).mean())


def compute_metrics(task, preds, labels) -> Dict[str, Optional[float]]:
    spec = resolve_task(task) if isinstance(task, str) else task
    preds = np.asarray(preds)
    labels = np.asarray(labels)
    if len(preds) != len(labels):
        raise ValueError(f"{len(preds)} predictions vs {len(labels)} labels")

    if spec.name == "cola":
        return {"mcc": _finite(matthews_corrcoef(labels, preds))}
    if spec.name in ("sst2", "qnli", "rte", "mnli"):
        return {"acc": simple_accuracy(preds, labels)}
    if spec.name in ("mrpc", "qqp"):
        acc = simple_accuracy(preds, labels)
        f1 = float(f1_score(y_true=labels, y_pred=preds))
        return {"acc": acc, "f1": f1, "acc_and_f1": (acc + f1) / 2}
    if spec.name == "stsb":
        pearson = _finite(pearsonr(preds, labels)[0])
        spearman = _finite(spearmanr(preds, labels)[0])
        both = None if pearson is None or spearman is None else (pearson + spearman) / 2
        return {"pearson": pearson, "spearman": spearman, "spearman_and_pearson": both}
    raise KeyError(spec.name)


def primary_value(spec: TaskSpec, eval_result: Dict[str, Dict[str, Optional[float]]]) -> Optional[float]:
    return eval_result[spec.eval_splits[0]].get(spec.primary_metric)


def resolve_eval_step(steps_per_epoch: int, evals_per_epoch: int, eval_step: Optional[int]) -> int:
    """Optimizer steps between in-epoch evaluations; 0 means epoch ends only."""
    if eval_step is not None and eval_step > 0:
        return eval_step
    if evals_per_epoch <= 0:
        return 0
    return max(1, steps_per_epoch // evals_per_epoch)


# --------------------------------------------------------------------------------------------
# Training
# --------------------------------------------------------------------------------------------
def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def is_no_decay_param(name: str, param: torch.Tensor) -> bool:
    """Biases, norm scales/offsets and other 1-D tensors (e.g. the MLR offsets) get no weight decay."""
    return param.ndim <= 1 or name.endswith(".bias") or "norm" in name.lower()


def build_optimizer(model: torch.nn.Module, learning_rate: float, weight_decay: float):
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        (no_decay if is_no_decay_param(name, param) else decay).append(param)
    groups = [
        {"params": decay, "weight_decay": weight_decay},
        {"params": no_decay, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(groups, lr=learning_rate, betas=(0.9, 0.999), eps=1e-6)


@torch.no_grad()
def evaluate(model, dataloaders: Dict[str, DataLoader], spec: TaskSpec, device, autocast_dtype):
    was_training = model.training
    model.eval()
    results = {}
    for split, loader in dataloaders.items():
        preds, labels = [], []
        for batch in loader:
            batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
            targets = batch.pop("labels")
            with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                logits = model(**batch).logits
            logits = logits.float()
            batch_preds = logits.squeeze(-1) if spec.is_regression else logits.argmax(dim=-1)
            preds.append(batch_preds.cpu().numpy())
            labels.append(targets.cpu().numpy())
        results[split] = compute_metrics(spec, np.concatenate(preds), np.concatenate(labels))
    if was_training:
        model.train()
    return results


def write_json_atomic(path: Path, payload: dict) -> None:
    temporary = path.with_name(f".{path.name}.tmp-{os.getpid()}")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    os.replace(temporary, path)


def git_commit() -> Optional[str]:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=str(REPO_ROOT), stderr=subprocess.DEVNULL, text=True
        ).strip()
    except Exception:  # noqa: BLE001
        return None


def setup_logger(output_dir: Path) -> logging.Logger:
    logger = logging.getLogger("run_glue")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(output_dir / "run.log")):
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    logger.propagate = False
    return logger


def run_cell(args, spec: TaskSpec, profile: Optional[ModelProfile]) -> dict:
    checkpoint = args.checkpoint.resolve()
    output_dir = args.output_dir.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    logger = setup_logger(output_dir)
    results_path = output_dir / "results.json"

    checkpoint_report = inspect_checkpoint(checkpoint, profile)
    logger.info("cell: task=%s lr=%g seed=%d epochs=%d", spec.name, args.learning_rate, args.seed, args.num_train_epochs)
    logger.info("checkpoint: %s", json.dumps(checkpoint_report, sort_keys=True))

    payload = {
        "status": "running",
        "task": spec.name,
        "primary_metric": spec.primary_metric,
        "metric_label": spec.metric_label,
        "eval_splits": list(spec.eval_splits),
        "learning_rate": args.learning_rate,
        "seed": args.seed,
        "num_train_epochs": args.num_train_epochs,
        "checkpoint": str(checkpoint),
        "model_profile": profile.name if profile else None,
        "checkpoint_config": checkpoint_report,
        "args": {key: (str(value) if isinstance(value, Path) else value) for key, value in vars(args).items()},
        "provenance": {
            "git_commit": git_commit(),
            "torch": torch.__version__,
            "cuda_device": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "hostname": os.uname().nodename,
            "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
            "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        },
        "evals": [],
        "best_result": None,
        "best_step": None,
        "final_result": None,
    }
    write_json_atomic(results_path, payload)

    try:
        set_seed(args.seed)
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu":
            logger.warning("no CUDA device: running on CPU (only practical for --max_steps smoke tests)")
        autocast_dtype = torch.bfloat16 if args.dtype == "bf16" else None
        attn_implementation = resolve_attn_implementation(args.attn_implementation, device)
        payload["attn_implementation"] = attn_implementation
        logger.info("attention implementation: %s", attn_implementation)

        tokenizer, tokenizer_source = load_tokenizer(checkpoint, args.tokenizer, logger)
        payload["tokenizer"] = tokenizer_source

        train_dataset, eval_datasets = build_datasets(
            spec,
            tokenizer,
            args.max_seq_length,
            use_token_type_ids=(args.token_type_ids == "tokenizer"),
            cache_dir=args.dataset_cache_dir,
            max_train_samples=args.max_train_samples,
            max_eval_samples=args.max_eval_samples,
        )
        logger.info(
            "data: train=%d %s", len(train_dataset), {split: len(ds) for split, ds in eval_datasets.items()}
        )

        model, config, load_report = build_model(checkpoint, spec, attn_implementation, logger)
        if len(tokenizer) != config.vocab_size:
            raise ValueError(f"tokenizer vocab {len(tokenizer)} != model vocab {config.vocab_size}")
        if tokenizer.pad_token_id != config.pad_token_id:
            raise ValueError(f"tokenizer pad id {tokenizer.pad_token_id} != model pad id {config.pad_token_id}")
        model.to(device)
        model.train()
        payload["load_report"] = load_report
        payload["num_parameters"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
        logger.info("trainable parameters: %s", f"{payload['num_parameters']:,}")

        collator = DataCollatorWithPadding(tokenizer, pad_to_multiple_of=8)
        generator = torch.Generator().manual_seed(args.seed)
        train_loader = DataLoader(
            train_dataset,
            batch_size=args.train_batch_size,
            shuffle=True,
            collate_fn=collator,
            num_workers=args.workers,
            pin_memory=device.type == "cuda",
            generator=generator,
        )
        eval_loaders = {
            split: DataLoader(
                dataset,
                batch_size=args.eval_batch_size,
                shuffle=False,
                collate_fn=collator,
                num_workers=args.workers,
                pin_memory=device.type == "cuda",
            )
            for split, dataset in eval_datasets.items()
        }

        steps_per_epoch = len(train_loader)
        total_steps = steps_per_epoch * args.num_train_epochs
        if args.max_steps is not None:
            total_steps = min(total_steps, args.max_steps)
        eval_step = resolve_eval_step(steps_per_epoch, args.evals_per_epoch, args.eval_step)
        warmup_steps = int(round(args.warmup_proportion * total_steps))

        optimizer = build_optimizer(model, args.learning_rate, args.weight_decay)
        scheduler = get_linear_schedule_with_warmup(optimizer, warmup_steps, total_steps)
        payload["train"] = {
            "steps_per_epoch": steps_per_epoch,
            "total_steps": total_steps,
            "warmup_steps": warmup_steps,
            "eval_step": eval_step,
            "train_batch_size": args.train_batch_size,
        }
        logger.info("schedule: %s", json.dumps(payload["train"]))
        write_json_atomic(results_path, payload)

        parameters = [param for param in model.parameters() if param.requires_grad]
        started = time.time()
        global_step = 0
        running_loss: List[float] = []
        best = None

        def record_eval(step: int) -> None:
            nonlocal best
            if payload["evals"] and payload["evals"][-1]["step"] == step:
                return
            eval_started = time.time()
            result = evaluate(model, eval_loaders, spec, device, autocast_dtype)
            value = primary_value(spec, result)
            entry = {
                "step": step,
                "epoch": step / steps_per_epoch,
                "elapsed_s": time.time() - started,
                "eval_s": time.time() - eval_started,
                **result,
            }
            payload["evals"].append(entry)
            payload["final_result"] = value
            if value is not None and (best is None or value > best):
                best = value
                payload["best_result"] = value
                payload["best_step"] = step
            logger.info(
                "eval step=%d epoch=%.2f %s=%s best=%s %s",
                step,
                entry["epoch"],
                spec.primary_metric,
                None if value is None else f"{value:.4f}",
                None if best is None else f"{best:.4f}",
                json.dumps(result, sort_keys=True),
            )
            write_json_atomic(results_path, payload)

        finished = False
        for epoch in range(args.num_train_epochs):
            for batch_index, batch in enumerate(train_loader):
                batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
                with torch.autocast(device.type, dtype=autocast_dtype, enabled=autocast_dtype is not None):
                    output = model(**batch)
                loss = output.loss
                if not torch.isfinite(loss):
                    raise FloatingPointError(f"non-finite training loss {loss.item()} at step {global_step}")
                loss.backward()
                if args.max_grad_norm and args.max_grad_norm > 0:
                    torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                global_step += 1
                running_loss.append(loss.item())

                if global_step % args.log_every == 0:
                    elapsed = time.time() - started
                    logger.info(
                        "step %d/%d epoch %d loss %.4f lr %.3e %.1f it/s",
                        global_step,
                        total_steps,
                        epoch,
                        float(np.mean(running_loss[-args.log_every :])),
                        scheduler.get_last_lr()[0],
                        global_step / max(elapsed, 1e-9),
                    )

                epoch_end = batch_index == steps_per_epoch - 1
                finished = global_step >= total_steps
                if (eval_step and global_step % eval_step == 0) or epoch_end or finished:
                    record_eval(global_step)
                if finished:
                    break
            if finished:
                break

        payload["train"].update(
            {
                "steps_run": global_step,
                "final_train_loss": float(np.mean(running_loss[-args.log_every :])) if running_loss else None,
                "wall_seconds": time.time() - started,
            }
        )
        if args.save_model:
            model_dir = output_dir / "model"
            model.save_pretrained(model_dir, safe_serialization=False)
            tokenizer.save_pretrained(model_dir)
            payload["saved_model"] = str(model_dir)
        payload["status"] = "ok"
        write_json_atomic(results_path, payload)
        logger.info(
            "done: %s best_result=%s (step %s) final=%s in %.0fs",
            spec.name,
            payload["best_result"],
            payload["best_step"],
            payload["final_result"],
            payload["train"]["wall_seconds"],
        )
        return payload
    except Exception as exc:
        payload["status"] = "failed"
        payload["error"] = f"{type(exc).__name__}: {exc}"
        write_json_atomic(results_path, payload)
        logger.exception("cell failed")
        raise


# --------------------------------------------------------------------------------------------
# Utility modes
# --------------------------------------------------------------------------------------------
def prepare_data(args) -> int:
    """Warm the HF caches so GPU jobs can run offline: every requested GLUE task + tokenizer."""
    for task in args.tasks:
        spec = resolve_task(task)
        dataset = load_dataset(GLUE_DATASET, spec.name, cache_dir=args.dataset_cache_dir)
        sizes = {split: len(dataset[split]) for split in ("train", *spec.eval_splits)}
        print(f"{spec.name}: {sizes}", flush=True)
    tokenizer_name = args.tokenizer or FALLBACK_TOKENIZER
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    print(f"tokenizer {tokenizer_name}: vocab={len(tokenizer)}", flush=True)
    return 0


def parse_args(argv: Optional[Sequence[str]] = None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, help="Stage 1 export dir (config.json + pytorch_model.bin [+ tokenizer])")
    parser.add_argument(
        "--model_profile",
        choices=sorted(MODEL_PROFILES),
        default=None,
        help="architecture contract the checkpoint must satisfy (strongly recommended)",
    )
    parser.add_argument("--task", help="GLUE task: " + ", ".join(TASK_ORDER))
    parser.add_argument("--output_dir", type=Path, help="cell directory for results.json / run.log")
    parser.add_argument("--tokenizer", default=None, help=f"defaults to the checkpoint dir, then {FALLBACK_TOKENIZER}")
    parser.add_argument("--dataset_cache_dir", default=None, help="HF datasets cache (default: HF_DATASETS_CACHE)")

    # Standard BERT GLUE recipe (batch 32, seq 128, 3 epochs, 10% warmup, wd 0.01, clip 1.0,
    # dev evaluation at each epoch end). Extra in-epoch evaluations do not change final_result.
    parser.add_argument("--learning_rate", type=float, default=2e-5)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--num_train_epochs", type=int, default=3)
    parser.add_argument("--train_batch_size", type=int, default=32)
    parser.add_argument("--eval_batch_size", type=int, default=128)
    parser.add_argument("--max_seq_length", type=int, default=128)
    parser.add_argument("--warmup_proportion", type=float, default=0.1)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument(
        "--evals_per_epoch",
        type=int,
        default=0,
        help="extra in-epoch dev evaluations per epoch; 0 (default) evaluates at epoch ends only",
    )
    parser.add_argument("--eval_step", type=int, default=None, help="override: evaluate every N optimizer steps")
    parser.add_argument("--log_every", type=int, default=50)
    parser.add_argument(
        "--attn_implementation",
        choices=("auto", "flash_attention_2", "sdpa"),
        default="auto",
        help="auto: FlashAttention-2 when flash-attn is installed on a CUDA device, else SDPA",
    )
    parser.add_argument(
        "--dtype",
        choices=("bf16", "fp32"),
        default="bf16",
        help="autocast dtype; fp32 disables autocast (flash attention still runs its q/k/v in bf16)",
    )
    parser.add_argument(
        "--token_type_ids",
        choices=("zeros", "tokenizer"),
        default="zeros",
        help="segment ids for sentence pairs; Stage 1 never trained segment 1, so zeros by default",
    )
    parser.add_argument("--workers", type=int, default=2, help="DataLoader workers")
    parser.add_argument("--save_model", action="store_true", help="also export the fine-tuned model (large)")

    # Smoke-test knobs.
    parser.add_argument("--max_steps", type=int, default=None, help="stop after N optimizer steps")
    parser.add_argument("--max_train_samples", type=int, default=None)
    parser.add_argument("--max_eval_samples", type=int, default=None)

    # Utility modes.
    parser.add_argument("--prepare_data", action="store_true", help="download GLUE + tokenizer into the caches and exit")
    parser.add_argument("--tasks", nargs="+", default=list(TASK_ORDER), help="tasks for --prepare_data")
    parser.add_argument("--validate_only", action="store_true", help="check --checkpoint against --model_profile and exit")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    if args.prepare_data:
        return prepare_data(args)

    if args.checkpoint is None:
        raise SystemExit("--checkpoint is required")
    profile = MODEL_PROFILES[args.model_profile] if args.model_profile else None
    if args.validate_only:
        report = inspect_checkpoint(args.checkpoint.resolve(), profile)
        print(json.dumps(report, indent=2, sort_keys=True))
        return 0

    if args.task is None or args.output_dir is None:
        raise SystemExit("--task and --output_dir are required")
    spec = resolve_task(args.task)
    run_cell(args, spec, profile)
    return 0


if __name__ == "__main__":
    sys.exit(main())

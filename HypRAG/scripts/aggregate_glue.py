#!/usr/bin/env python3
"""Aggregate GLUE sweep cells into the comparison table.

Each run root (written by scripts/glue_sweep.py) holds
``cells/<task>/lr<lr>_seed<seed>/results.json``. Several run roots become side-by-side
columns, one per Stage 1 model.

For each task, the learning rate with the best mean dev score over seeds is selected, and
mean +/- std over seeds at that LR is reported (population std, as np.std). The per-cell
score is ``final_result``, the dev score at the end of fine-tuning. GLUE avg is the unweighted
mean of the per-task means.

Scores are x100. Only cells with ``status == "ok"`` count unless --include-running is given.

Usage:
    python scripts/aggregate_glue.py RUN_ROOT [RUN_ROOT ...] [--name NAME ...] [--detail]
        [--output-md summary.md] [--output-json summary.json]
"""

import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Optional

TASK_ORDER = ("cola", "sst2", "mrpc", "stsb", "qqp", "qnli", "rte", "mnli")
TASK_LABELS = {
    "cola": ("COLA", "MCC"),
    "sst2": ("SST-2", "Acc"),
    "mrpc": ("MRPC", "Acc/F1"),
    "stsb": ("STS-B", "Pear/Spear"),
    "qqp": ("QQP", "Acc/F1"),
    "qnli": ("QNLI", "Acc"),
    "rte": ("RTE", "Acc"),
    "mnli": ("MNLI", "Acc(m)"),
}
DEFAULT_GRID = {"lrs": ("1e-5", "2e-5", "3e-5", "4e-5", "5e-5"), "seeds": ("0", "1", "2")}


def find_cells(root: Path) -> List[Path]:
    base = root / "cells" if (root / "cells").is_dir() else root
    return sorted(base.glob("*/lr*_seed*/results.json"))


def format_lr(value: float) -> str:
    """2e-05 -> 2e-5, matching the directory naming."""
    text = f"{value:.0e}"
    mantissa, exponent = text.split("e")
    return f"{mantissa}e{int(exponent)}"


def load_run(root: Path, include_running: bool) -> dict:
    """Collect per-task cell scores (``final_result``) from one run root."""
    tasks: Dict[str, Dict[str, Dict[str, float]]] = defaultdict(dict)  # task -> lr -> seed -> best
    statuses = defaultdict(int)
    metric_labels = {}
    for path in find_cells(root):
        try:
            payload = json.loads(path.read_text())
        except json.JSONDecodeError:
            statuses["unreadable"] += 1
            continue
        status = payload.get("status", "unknown")
        statuses[status] += 1
        if status != "ok" and not (include_running and status == "running"):
            continue
        score = payload.get("final_result")
        if score is None or (isinstance(score, float) and math.isnan(score)):
            statuses["no_result"] += 1
            continue
        task = payload["task"]
        lr = format_lr(float(payload["learning_rate"]))
        seed = str(payload["seed"])
        tasks[task][lr] = {**tasks[task].get(lr, {}), seed: float(score)}
        metric_labels[task] = payload.get("metric_label", TASK_LABELS.get(task, ("", ""))[1])
    return {
        "root": str(root),
        "tasks": dict(tasks),
        "statuses": dict(statuses),
        "metric_labels": metric_labels,
    }


def summarize_task(cells: Dict[str, Dict[str, float]]) -> dict:
    """Mean/std over seeds at the LR with the best mean."""
    all_values = [value for per_seed in cells.values() for value in per_seed.values()]
    best_lr, best_mean, best_std, best_n = None, None, None, 0
    for lr, per_seed in cells.items():
        values = list(per_seed.values())
        mean = statistics.fmean(values)
        if best_mean is None or mean > best_mean:
            best_lr = lr
            best_mean = mean
            best_std = statistics.pstdev(values) if len(values) > 1 else 0.0
            best_n = len(values)
    return {
        "best_lr": best_lr,
        "mean_at_best_lr": best_mean,
        "std_at_best_lr": best_std,
        "seeds_at_best_lr": best_n,
        "cells": len(all_values),
    }


def summarize_run(run: dict, expected_cells_per_task: int) -> dict:
    summary = {"root": run["root"], "statuses": run["statuses"], "tasks": {}}
    for task in TASK_ORDER:
        if task in run["tasks"]:
            summary["tasks"][task] = summarize_task(run["tasks"][task])
    complete = [task for task in TASK_ORDER if task in summary["tasks"]]
    summary["tasks_reported"] = len(complete)
    summary["cells_reported"] = sum(entry["cells"] for entry in summary["tasks"].values())
    summary["cells_expected"] = expected_cells_per_task * len(TASK_ORDER)
    if complete:
        summary["glue_avg_mean_at_best_lr"] = statistics.fmean(
            summary["tasks"][t]["mean_at_best_lr"] for t in complete
        )
    else:
        summary["glue_avg_mean_at_best_lr"] = None
    return summary


def pct(value: Optional[float], digits: int = 2) -> str:
    return "—" if value is None else f"{100 * value:.{digits}f}"


def render_markdown(names: List[str], summaries: List[dict], detail: bool, runs: List[dict]) -> str:
    score_desc = "the dev score at the end of fine-tuning (`final_result`)"
    lines = ["# GLUE dev results — Stage 1 hyperbolic ALBert exports", ""]
    lines.append(
        "Fine-tuning sweep per checkpoint: 8 GLUE tasks x LR in {1,2,3,4,5}e-5 x 3 seeds, 3 epochs, "
        f"seq-len 128, batch 32. Per-cell score = {score_desc}. Scores x100."
    )
    lines.append("")

    lines.append("## Coverage")
    lines.append("")
    lines.append("| Model | run root | cells ok / expected | tasks | cell statuses |")
    lines.append("|---|---|---|---|---|")
    for name, summary in zip(names, summaries):
        statuses = ", ".join(f"{k}={v}" for k, v in sorted(summary["statuses"].items())) or "none"
        lines.append(
            f"| {name} | `{summary['root']}` | {summary['cells_reported']} / {summary['cells_expected']} "
            f"| {summary['tasks_reported']} / {len(TASK_ORDER)} | {statuses} |"
        )
    lines.append("")

    header = "| Task | Metric | " + " | ".join(names) + " |"
    rule = "|---|---|" + "---|" * len(names)

    lines.append("## GLUE dev scores — mean ± std over seeds at the best LR")
    lines.append("")
    lines.append(
        "_Per task, the LR with the best mean over seeds is selected on dev; mean ± std over seeds at "
        "that LR is reported. GLUE avg = unweighted mean over the tasks reported; a column with fewer "
        "than 8 tasks is not comparable to a complete one (see Coverage)._"
    )
    lines.append("")
    lines.append(header)
    lines.append(rule)
    for task in TASK_ORDER:
        label, metric = TASK_LABELS[task]
        cells = []
        for summary in summaries:
            entry = summary["tasks"].get(task)
            if entry is None:
                cells.append("—")
            else:
                cells.append(
                    f"{pct(entry['mean_at_best_lr'], 1)} ± {pct(entry['std_at_best_lr'], 1)} "
                    f"(lr {entry['best_lr']}, n={entry['seeds_at_best_lr']})"
                )
        lines.append(f"| **{label}** | {metric} | " + " | ".join(cells) + " |")
    lines.append(
        "| **GLUE avg** | | "
        + " | ".join(f"**{pct(s['glue_avg_mean_at_best_lr'])}**" for s in summaries)
        + " |"
    )
    lines.append("")

    if detail:
        for name, run in zip(names, runs):
            lines.append(f"## Cell grid — {name}")
            lines.append("")
            for task in TASK_ORDER:
                if task not in run["tasks"]:
                    continue
                lrs = sorted(run["tasks"][task], key=float)
                seeds = sorted({seed for per_seed in run["tasks"][task].values() for seed in per_seed}, key=int)
                lines.append(f"**{TASK_LABELS[task][0]}** ({TASK_LABELS[task][1]})")
                lines.append("")
                lines.append("| LR | " + " | ".join(f"seed {s}" for s in seeds) + " | mean |")
                lines.append("|---|" + "---|" * (len(seeds) + 1))
                for lr in lrs:
                    per_seed = run["tasks"][task][lr]
                    values = [per_seed.get(seed) for seed in seeds]
                    present = [v for v in values if v is not None]
                    mean = statistics.fmean(present) if present else None
                    lines.append(
                        f"| {lr} | " + " | ".join(pct(v) for v in values) + f" | {pct(mean)} |"
                    )
                lines.append("")
    return "\n".join(lines) + "\n"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("roots", nargs="+", type=Path, help="sweep run roots (one column each)")
    parser.add_argument("--name", action="append", default=None, help="column name per root (default: dir name)")
    parser.add_argument("--output-md", type=Path, default=None)
    parser.add_argument("--output-json", type=Path, default=None)
    parser.add_argument("--detail", action="store_true", help="also print the LR x seed grid per task")
    parser.add_argument("--include-running", action="store_true", help="count cells still running (partial best)")
    parser.add_argument("--lrs", type=int, default=len(DEFAULT_GRID["lrs"]), help="grid LRs per task (coverage)")
    parser.add_argument("--seeds", type=int, default=len(DEFAULT_GRID["seeds"]), help="grid seeds per LR (coverage)")
    args = parser.parse_args(argv)

    names = args.name or [root.resolve().name for root in args.roots]
    if len(names) != len(args.roots):
        parser.error("--name must be given once per run root")

    runs = [load_run(root.resolve(), args.include_running) for root in args.roots]
    summaries = [summarize_run(run, args.lrs * args.seeds) for run in runs]
    markdown = render_markdown(names, summaries, args.detail, runs)
    sys.stdout.write(markdown)

    if args.output_md:
        args.output_md.parent.mkdir(parents=True, exist_ok=True)
        args.output_md.write_text(markdown)
    if args.output_json:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(
            json.dumps(
                {
                    "runs": dict(zip(names, summaries)),
                    "cells": dict(zip(names, [r["tasks"] for r in runs])),
                },
                indent=2,
                sort_keys=True,
            )
            + "\n"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())

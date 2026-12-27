"""Summarise GLUE sweeps: mean +- std over seeds at the best learning rate.

For every model directory under RESULTS_ROOT (default outputs/glue) and every task:
  1. each cell's score is its ``best_result`` (the task's primary dev metric, maximised
     over the in-training evaluations; see below),
  2. scores are averaged over seeds separately for each learning rate,
  3. the learning rate with the highest seed-mean is selected,
  4. that LR's mean +- population std (ddof=0) over seeds is reported, x100.
The GLUE average is the unweighted mean of the 8 per-task means.

Primary metrics: CoLA MCC; SST-2, QNLI, RTE accuracy; MNLI matched accuracy;
MRPC and QQP (accuracy + F1)/2; STS-B (Pearson + Spearman)/2.

Usage:
    python scripts/summarize_glue.py                    # every model in outputs/glue
    python scripts/summarize_glue.py outputs/glue --models lresnet_1x tangentattnres_1x
    python scripts/summarize_glue.py --details          # also per-LR tables and best LRs
"""
import argparse
import json
import os
import re
import statistics
import sys

TASKS = ["cola", "sst-2", "mrpc", "sts-b", "qqp", "qnli", "rte", "mnli"]
TASK_NAMES = ["CoLA", "SST-2", "MRPC", "STS-B", "QQP", "QNLI", "RTE", "MNLI"]
RESIDUALS = ["lresnet", "lattnres", "tangentres", "tangentattnres"]
PRETTY = {"lresnet": "LResNet", "lattnres": "LAttnRes",
          "tangentres": "TangentRes", "tangentattnres": "TangentAttnRes"}
CELL_RE = re.compile(r"^lr([0-9.e-]+)_seed(\d+)$")


def model_sort_key(name):
    m = re.match(r"^([a-z]+)_(\d+)x$", name)
    if m and m.group(1) in RESIDUALS:
        return (0, int(m.group(2)), RESIDUALS.index(m.group(1)), name)
    return (1, 0, 0, name)


def pretty(name):
    m = re.match(r"^([a-z]+)_(\d+x)$", name)
    if m and m.group(1) in PRETTY:
        return f"{PRETTY[m.group(1)]} {m.group(2)}"
    return name


def load_task(task_dir):
    """-> ({lr: [scores]}, n_incomplete)"""
    by_lr, incomplete = {}, 0
    if not os.path.isdir(task_dir):
        return by_lr, incomplete
    for cell in sorted(os.listdir(task_dir)):
        m = CELL_RE.match(cell)
        if not m:
            continue
        path = os.path.join(task_dir, cell)
        res = os.path.join(path, "results.json")
        if not (os.path.exists(os.path.join(path, ".done")) and os.path.exists(res)):
            incomplete += 1
            continue
        with open(res) as f:
            score = json.load(f).get("best_result")
        if score is None:
            incomplete += 1
            continue
        by_lr.setdefault(m.group(1), []).append(100.0 * score)
    return by_lr, incomplete


def summarise(by_lr, n_seeds):
    """Pick the LR with the best seed-mean. Only LRs with all seeds present qualify."""
    full = {lr: s for lr, s in by_lr.items() if len(s) >= n_seeds}
    if not full:
        return None
    lr = max(full, key=lambda k: statistics.fmean(full[k]))
    s = full[lr]
    return dict(lr=lr, mean=statistics.fmean(s), std=statistics.pstdev(s), n=len(s),
                per_lr={k: statistics.fmean(v) for k, v in sorted(by_lr.items(), key=lambda kv: float(kv[0]))})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("results_root", nargs="?", default="outputs/glue")
    ap.add_argument("--models", nargs="+", help="model dirs to include (default: all)")
    ap.add_argument("--seeds", type=int, default=3, help="seeds required per LR (default 3)")
    ap.add_argument("--details", action="store_true", help="print best LR and per-LR means")
    args = ap.parse_args()

    if not os.path.isdir(args.results_root):
        sys.exit(f"no results at {args.results_root}")
    models = args.models or sorted(
        (d for d in os.listdir(args.results_root) if os.path.isdir(os.path.join(args.results_root, d))),
        key=model_sort_key)

    rows, notes, details = [], [], []
    for model in models:
        cells, means = [], []
        for task in TASKS:
            by_lr, incomplete = load_task(os.path.join(args.results_root, model, task))
            r = summarise(by_lr, args.seeds)
            n_done = sum(len(v) for v in by_lr.values())
            partial = incomplete > 0 or n_done < 5 * args.seeds
            if partial:
                notes.append(f"{model}/{task}: {n_done} complete cells, {incomplete} incomplete")
            if r is None:
                cells.append("—")
                continue
            cells.append(f"{r['mean']:.1f} ± {r['std']:.1f}" + ("*" if partial else ""))
            means.append(r["mean"])
            details.append((model, task, r))
        avg = f"**{statistics.fmean(means):.2f}**" if len(means) == len(TASKS) else "—"
        rows.append(f"| {pretty(model)} | " + " | ".join(cells) + f" | {avg} |")

    print("GLUE dev, x100: mean ± std over seeds at the LR with the best seed-mean\n")
    print("| Model | " + " | ".join(TASK_NAMES) + " | **Avg** |")
    print("|---" * (len(TASKS) + 2) + "|")
    print("\n".join(rows))
    if notes:
        print("\n\\* sweep incomplete for this task (details on stderr)")

    if args.details:
        print("\n| Model | Task | best LR | n seeds | seed-mean by LR (1e-5 → 5e-5) |")
        print("|---|---|---|---|---|")
        for model, task, r in details:
            per = " · ".join(f"{v:.1f}" for v in r["per_lr"].values())
            print(f"| {pretty(model)} | {task} | {r['lr']} | {r['n']} | {per} |")

    if notes:
        print("\nIncomplete sweeps (re-run scripts/finetune_glue.sh to finish them):", file=sys.stderr)
        for n in notes:
            print("  " + n, file=sys.stderr)


if __name__ == "__main__":
    main()

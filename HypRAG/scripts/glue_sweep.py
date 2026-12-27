#!/usr/bin/env python3
"""Run the full GLUE fine-tuning grid for one Stage 1 checkpoint.

The grid is 8 tasks x learning rates {1,2,3,4,5}e-5 x seeds {0,1,2} = 120 cells, each one
``run_glue.py`` process on one GPU. This script runs one worker per GPU on the local machine;
workers claim cells through lock files in the run root, so the same command can be started in
any number of jobs/nodes that share the filesystem, and they drain one grid together. Finished
cells (``results.json`` with ``status == "ok"``) are skipped, so re-running resumes.

    python scripts/glue_sweep.py --profile h756-lresnet \
        --checkpoint checkpoints/h756-lresnet \
        --run_root glue/h756-lresnet --gpus 0,1,2,3

When the grid is complete, ``scripts/aggregate_glue.py glue/h756-lresnet`` prints the table.
A worker that dies hard (node failure, preemption) leaves its cell's lock behind; re-run with
``--clear_locks`` once no other worker is active to make those cells claimable again.
"""
import argparse
import json
import os
import socket
import subprocess
import sys
import time
from pathlib import Path
from threading import Thread

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))

from run_glue import MODEL_PROFILES  # noqa: E402

# Longest first, so the big tasks start while short ones fill the gaps.
TASKS = ("mnli", "qqp", "qnli", "sst2", "cola", "stsb", "mrpc", "rte")
LRS = ("1e-5", "2e-5", "3e-5", "4e-5", "5e-5")
SEEDS = ("0", "1", "2")


def cell_dir(run_root: Path, task: str, lr: str, seed: str) -> Path:
    return run_root / "cells" / task / f"lr{lr}_seed{seed}"


def cell_done(path: Path) -> bool:
    try:
        return json.loads((path / "results.json").read_text()).get("status") == "ok"
    except (FileNotFoundError, json.JSONDecodeError):
        return False


def try_claim(path: Path) -> bool:
    path.mkdir(parents=True, exist_ok=True)
    try:
        fd = os.open(path / ".lock", os.O_CREAT | os.O_EXCL | os.O_WRONLY)
    except FileExistsError:
        return False
    with os.fdopen(fd, "w") as handle:
        handle.write(f"{socket.gethostname()} pid={os.getpid()} {time.strftime('%Y-%m-%dT%H:%M:%S')}\n")
    return True


def failures(path: Path) -> int:
    try:
        return int((path / ".failures").read_text())
    except (FileNotFoundError, ValueError):
        return 0


def worker(gpu: str, cells, args, extra):
    env = dict(os.environ)
    if gpu != "cpu":
        env["CUDA_VISIBLE_DEVICES"] = gpu
    claimed_any = True
    while claimed_any:  # repeat passes so failed cells get their retry
        claimed_any = False
        for task, lr, seed in cells:
            path = cell_dir(args.run_root, task, lr, seed)
            if cell_done(path) or failures(path) >= args.max_attempts or not try_claim(path):
                continue
            claimed_any = True
            run_cell(gpu, env, path, task, lr, seed, args, extra)


def run_cell(gpu, env, path, task, lr, seed, args, extra):
    command = [
        sys.executable, str(REPO_ROOT / "run_glue.py"),
        "--checkpoint", str(args.checkpoint),
        "--model_profile", args.profile,
        "--task", task,
        "--learning_rate", lr,
        "--seed", seed,
        "--output_dir", str(path),
        *extra,
    ]
    print(f"[gpu {gpu}] start {task} lr={lr} seed={seed}", flush=True)
    with open(path / "stdout.log", "a") as log:
        code = subprocess.call(command, env=env, stdout=log, stderr=subprocess.STDOUT, cwd=REPO_ROOT)
    if code != 0:
        (path / ".failures").write_text(str(failures(path) + 1))
    print(f"[gpu {gpu}] {'done' if code == 0 else f'FAILED (exit {code})'} {task} lr={lr} seed={seed}", flush=True)
    (path / ".lock").unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--profile", required=True, choices=sorted(MODEL_PROFILES))
    parser.add_argument("--checkpoint", required=True, type=Path, help="Stage 1 export directory")
    parser.add_argument("--run_root", required=True, type=Path, help="where cells/<task>/lr*_seed*/ are written")
    parser.add_argument(
        "--gpus",
        default=None,
        help="comma-separated local GPU ids, one worker each (default: every visible GPU; 'cpu' for a CPU smoke test)",
    )
    parser.add_argument("--tasks", nargs="+", default=list(TASKS))
    parser.add_argument("--lrs", nargs="+", default=list(LRS))
    parser.add_argument("--seeds", nargs="+", default=list(SEEDS))
    parser.add_argument("--max_attempts", type=int, default=2, help="stop retrying a cell after this many failures")
    parser.add_argument("--clear_locks", action="store_true", help="remove stale locks and failure counts first")
    args, extra = parser.parse_known_args()  # anything else is passed through to run_glue.py
    args.checkpoint = args.checkpoint.resolve()
    args.run_root = args.run_root.resolve()

    if args.gpus is None:
        import torch

        count = torch.cuda.device_count()
        gpus = [str(i) for i in range(count)] if count else ["cpu"]
    else:
        gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]

    cells = [(task, lr, seed) for task in args.tasks for lr in args.lrs for seed in args.seeds]
    if args.clear_locks:
        for task, lr, seed in cells:
            path = cell_dir(args.run_root, task, lr, seed)
            (path / ".lock").unlink(missing_ok=True)
            (path / ".failures").unlink(missing_ok=True)

    args.run_root.mkdir(parents=True, exist_ok=True)
    (args.run_root / "sweep.json").write_text(
        json.dumps(
            {"profile": args.profile, "checkpoint": str(args.checkpoint), "tasks": args.tasks,
             "lrs": args.lrs, "seeds": args.seeds, "run_glue_args": extra},
            indent=2,
        )
        + "\n"
    )
    print(f"{len(cells)} cells, {sum(cell_done(cell_dir(args.run_root, *c)) for c in cells)} already done; "
          f"workers on {gpus}", flush=True)

    threads = [Thread(target=worker, args=(gpu, cells, args, extra)) for gpu in gpus]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()

    remaining = [c for c in cells if not cell_done(cell_dir(args.run_root, *c))]
    print(f"{len(cells) - len(remaining)}/{len(cells)} cells complete", flush=True)
    return 0 if not remaining else 1


if __name__ == "__main__":
    sys.exit(main())

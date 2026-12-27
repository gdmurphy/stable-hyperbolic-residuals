"""Print the held-out perplexity results from the eval JSONs as two tables: every residual
connection (plus the Euclidean control), and learned vs. uniform attention weights.

    python summarize.py [--results results]
"""
from __future__ import annotations
import argparse, json, os

from runs import RUNS

METRICS = ["wikitext", "lambada", "c4", "openwebtext"]
HEADER = ["WikiText", "LAMBADA", "C4", "OpenWebText"]

RESIDUALS = ["euc_deepseek_1x", "euc_deepseek_2x", "euc_deepseek_1x_attnres", "euc_deepseek_2x_attnres"] + [
    f"helm_d_{s}_{r}" for r in ("mobius", "spacelike", "lresnet", "tangentres", "lattnres", "tangentattnres")
    for s in ("1x", "2x")]
UNIFORM = [f"helm_d_{s}_{r}{u}" for s in ("1x", "2x") for r in ("lattnres", "tangentattnres") for u in ("", "_unif")]


def row(results_dir, run):
    path = os.path.join(results_dir, f"{run}.json")
    if os.path.isfile(path):
        d = json.load(open(path))
        cells = [f"{d[m]['byte_ppl']:,.1f}" if "byte_ppl" in d.get(m, {}) else "--" for m in METRICS]
    else:
        cells = ["missing"] * len(METRICS)
    return f"| {RUNS[run]['label']} | " + " | ".join(cells) + " |"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="results")
    args = ap.parse_args()
    for title, runs in [("Residual connections", RESIDUALS), ("Learned vs. uniform attention weights", UNIFORM)]:
        print(f"\n### {title}\n")
        print("| Model | " + " | ".join(HEADER) + " |")
        print("|---|" + "---|" * len(HEADER))
        for run in runs:
            print(row(args.results, run))
    print("\nToken-level perplexity, lower is better. 'missing' = no eval JSON (for the Möbius runs, "
          "training aborts on a non-finite loss, so there is nothing to evaluate).")


if __name__ == "__main__":
    main()

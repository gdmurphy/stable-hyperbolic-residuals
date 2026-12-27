"""scripts/aggregate_glue.py on a synthetic sweep tree."""
import importlib.util
import json
import math
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location("aggregate_glue", REPO_ROOT / "scripts" / "aggregate_glue.py")
aggregate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(aggregate)


def write_cell(root, task, lr, seed, final, status="ok", metric_label="Acc", best=None):
    cell = root / "cells" / task / f"lr{lr}_seed{seed}"
    cell.mkdir(parents=True, exist_ok=True)
    (cell / "results.json").write_text(
        json.dumps(
            {
                "status": status,
                "task": task,
                "learning_rate": float(lr),
                "seed": seed,
                "best_result": final if best is None else best,
                "final_result": final,
                "metric_label": metric_label,
            }
        )
    )


def test_format_lr_matches_directory_names():
    assert aggregate.format_lr(2e-5) == "2e-5"
    assert aggregate.format_lr(5e-05) == "5e-5"


def test_best_lr_by_seed_mean_with_std(tmp_path):
    root = tmp_path / "run"
    for seed, value in zip((0, 1, 2), (0.60, 0.62, 0.64)):
        write_cell(root, "rte", "1e-5", seed, value)
    for seed, value in zip((0, 1, 2), (0.70, 0.50, 0.66)):  # one lucky seed, lower mean
        write_cell(root, "rte", "2e-5", seed, value)
    write_cell(root, "rte", "3e-5", 0, 0.30, status="failed")
    write_cell(root, "cola", "2e-5", 0, 0.35, metric_label="MCC")

    summary = aggregate.summarize_run(aggregate.load_run(root, include_running=False), expected_cells_per_task=15)
    rte = summary["tasks"]["rte"]
    assert rte["best_lr"] == "1e-5"
    assert math.isclose(rte["mean_at_best_lr"], 0.62)
    assert math.isclose(rte["std_at_best_lr"], math.sqrt((0.02**2 + 0 + 0.02**2) / 3))
    assert rte["seeds_at_best_lr"] == 3 and rte["cells"] == 6
    assert summary["statuses"] == {"ok": 7, "failed": 1}
    assert summary["cells_expected"] == 15 * 8
    assert math.isclose(summary["glue_avg_mean_at_best_lr"], (0.62 + 0.35) / 2)


def test_final_result_is_aggregated_not_best(tmp_path):
    root = tmp_path / "run"
    write_cell(root, "rte", "2e-5", 0, final=0.60, best=0.70)  # peaked mid-training, ended lower
    rte = aggregate.summarize_run(aggregate.load_run(root, False), 15)["tasks"]["rte"]
    assert math.isclose(rte["mean_at_best_lr"], 0.60)


def test_markdown_and_cli(tmp_path, capsys):
    roots = []
    for name, value in (("a", 0.5), ("b", 0.6)):
        root = tmp_path / name
        write_cell(root, "sst2", "2e-5", 0, value)
        roots.append(root)
    md = tmp_path / "out" / "summary.md"
    js = tmp_path / "out" / "summary.json"
    argv = [str(r) for r in roots] + ["--name", "model-a", "--name", "model-b", "--detail",
                                      "--output-md", str(md), "--output-json", str(js)]
    assert aggregate.main(argv) == 0
    text = md.read_text()
    assert "| Task | Metric | model-a | model-b |" in text
    assert "| **SST-2** | Acc | 50.0 ± 0.0 (lr 2e-5, n=1) | 60.0 ± 0.0 (lr 2e-5, n=1) |" in text
    assert "## Cell grid — model-b" in text
    assert json.loads(js.read_text())["runs"]["model-a"]["tasks"]["sst2"]["best_lr"] == "2e-5"
    assert "model-a" in capsys.readouterr().out

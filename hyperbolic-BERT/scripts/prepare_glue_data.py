"""Download GLUE via HuggingFace `datasets` and emit TSVs in the column layouts
that this repo's processors (processors/glue.py) expect.

Usage:  python scripts/prepare_glue_data.py --output_root data/glue

Per-task layout (1-indexed line, 0-indexed columns):
  cola  : NO header. line[1]=label, line[3]=text_a.            (cols: source, label, _, sentence)
  sst-2 : header. line[0]=text_a, line[1]=label.
  mrpc  : header. line[3]=text_a, line[4]=text_b, line[0]=label, line[1..2]=ids.
  sts-b : header. line[7]=text_a, line[8]=text_b, line[-1]=label, line[0]=guid.
  qqp   : header. line[3]=text_a, line[4]=text_b, line[5]=label, line[0]=id.
  qnli  : header. line[1]=text_a, line[2]=text_b, line[-1]=label, line[0]=id.
  rte   : header. line[1]=text_a, line[2]=text_b, line[-1]=label, line[0]=id.
  mnli  : header. line[8]=text_a, line[9]=text_b, line[-1]=label, line[0]=guid.
          Dev file must be named dev_matched.tsv.
"""
import argparse
import csv
import os
from datasets import load_dataset

# The bare id "glue" is rejected by datasets>=4 ("Repository id must be
# 'namespace/name'"); the namespaced repo is parquet-only and loads fine.
HF_GLUE = "nyu-mll/glue"


def write_tsv(rows, path, header=None):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8", newline="") as f:
        w = csv.writer(f, delimiter="\t", quoting=csv.QUOTE_NONE,
                       escapechar="\\")
        if header is not None:
            w.writerow(header)
        for r in rows:
            w.writerow(r)


def clean(s):
    if s is None:
        return ""
    return str(s).replace("\t", " ").replace("\n", " ").replace("\r", " ")


def emit_cola(ds, out_dir):
    # No header. cols: source, label, _, sentence.
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = [["src", str(ex["label"]), "_", clean(ex["sentence"])] for ex in ds[split]]
        write_tsv(rows, os.path.join(out_dir, fname), header=None)


def emit_sst2(ds, out_dir):
    # Header. cols: sentence, label.
    header = ["sentence", "label"]
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = [[clean(ex["sentence"]), str(ex["label"])] for ex in ds[split]]
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


def emit_mrpc(ds, out_dir):
    # Header. cols: Quality, #1 ID, #2 ID, #1 String, #2 String.
    # Processor reads label=line[0], text_a=line[3], text_b=line[4].
    header = ["Quality", "#1 ID", "#2 ID", "#1 String", "#2 String"]
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = [[str(ex["label"]), str(i), str(i), clean(ex["sentence1"]),
                 clean(ex["sentence2"])] for i, ex in enumerate(ds[split])]
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


def emit_stsb(ds, out_dir):
    # Header. Needs columns up to index 8 plus label at -1.
    # Lay out: idx, genre, filename, year, old_index, source1, source2, sentence1, sentence2, score
    header = ["index", "genre", "filename", "year", "old_index", "source1",
              "source2", "sentence1", "sentence2", "score"]
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = []
        for i, ex in enumerate(ds[split]):
            rows.append([str(i), "main", "main.txt", "2017", str(i), "src1", "src2",
                         clean(ex["sentence1"]), clean(ex["sentence2"]),
                         f"{float(ex['label']):.3f}"])
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


def emit_qqp(ds, out_dir):
    # Header. cols: id, qid1, qid2, question1, question2, is_duplicate.
    header = ["id", "qid1", "qid2", "question1", "question2", "is_duplicate"]
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = []
        for i, ex in enumerate(ds[split]):
            rows.append([str(i), str(i * 2), str(i * 2 + 1),
                         clean(ex["question1"]), clean(ex["question2"]),
                         str(ex["label"])])
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


def emit_qnli(ds, out_dir):
    # Header. cols: index, question, sentence, label.
    header = ["index", "question", "sentence", "label"]
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = []
        label_map = {0: "entailment", 1: "not_entailment"}
        for i, ex in enumerate(ds[split]):
            lbl = label_map.get(int(ex["label"]), str(ex["label"]))
            rows.append([str(i), clean(ex["question"]), clean(ex["sentence"]), lbl])
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


def emit_rte(ds, out_dir):
    # Header. cols: index, sentence1, sentence2, label.
    header = ["index", "sentence1", "sentence2", "label"]
    for split, fname in [("train", "train.tsv"), ("validation", "dev.tsv")]:
        rows = []
        label_map = {0: "entailment", 1: "not_entailment"}
        for i, ex in enumerate(ds[split]):
            lbl = label_map.get(int(ex["label"]), str(ex["label"]))
            rows.append([str(i), clean(ex["sentence1"]), clean(ex["sentence2"]), lbl])
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


def emit_mnli(ds, out_dir):
    # Header. Processor reads guid=line[0], text_a=line[8], text_b=line[9], label=line[-1].
    # Provide a 12-col layout matching the official MNLI TSV columns.
    header = ["index", "promptID", "pairID", "genre", "sentence1_binary_parse",
              "sentence2_binary_parse", "sentence1_parse", "sentence2_parse",
              "sentence1", "sentence2", "label1", "gold_label"]
    label_map = {0: "entailment", 1: "neutral", 2: "contradiction"}
    for split, fname in [("train", "train.tsv"), ("validation_matched", "dev_matched.tsv")]:
        rows = []
        for i, ex in enumerate(ds[split]):
            lbl = label_map.get(int(ex["label"]), str(ex["label"]))
            rows.append([str(i), str(i), str(i), "fiction", "_", "_", "_", "_",
                         clean(ex["premise"]), clean(ex["hypothesis"]),
                         lbl, lbl])
        write_tsv(rows, os.path.join(out_dir, fname), header=header)


EMITTERS = {
    "cola": ("cola", emit_cola),
    "sst-2": ("sst2", emit_sst2),
    "mrpc": ("mrpc", emit_mrpc),
    "sts-b": ("stsb", emit_stsb),
    "qqp": ("qqp", emit_qqp),
    "qnli": ("qnli", emit_qnli),
    "rte": ("rte", emit_rte),
    "mnli": ("mnli", emit_mnli),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--output_root", required=True,
                    help="Directory under which per-task subdirectories are created.")
    ap.add_argument("--hf_cache", default=None)
    ap.add_argument("--tasks", nargs="+", default=list(EMITTERS.keys()))
    args = ap.parse_args()

    if args.hf_cache:
        os.environ["HF_DATASETS_CACHE"] = args.hf_cache

    for task in args.tasks:
        if task not in EMITTERS:
            print(f"SKIP unknown task {task}")
            continue
        hf_name, fn = EMITTERS[task]
        out_dir = os.path.join(args.output_root, task)
        print(f"=== {task} (hf={HF_GLUE}/{hf_name}) -> {out_dir} ===", flush=True)
        ds = load_dataset(HF_GLUE, hf_name, cache_dir=args.hf_cache)
        fn(ds, out_dir)
        for f in sorted(os.listdir(out_dir)):
            print(f"  {f}: {os.path.getsize(os.path.join(out_dir, f))} bytes", flush=True)
    print("ALL DONE")


if __name__ == "__main__":
    main()

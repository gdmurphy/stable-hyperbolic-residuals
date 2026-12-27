"""
Download the four held-out eval corpora used by eval.py to a local directory, so the
eval itself needs no network.

C4 and OpenWebText are far too large to download in full for the 500 documents each
metric actually uses, so they are streamed and only the needed slice is saved.
"""
from __future__ import annotations
import argparse, os, sys
from datasets import Dataset, load_dataset


def save(ds, out_dir, name):
    ds.save_to_disk(out_dir)
    print(f"[prep] saved {name}: {len(ds)} rows -> {out_dir}", flush=True)


def prep_wikitext(root):
    ds = load_dataset("wikitext", "wikitext-103-raw-v1", split="test")
    save(ds, os.path.join(root, "wikitext_test"), "wikitext")


def prep_lambada(root):
    ds = load_dataset("EleutherAI/lambada_openai", split="test")
    save(ds, os.path.join(root, "lambada_test"), "lambada")


def prep_stream_text(root, repo, out_name, num_docs, **kw):
    """Stream a big corpus and keep only the first num_docs texts."""
    ds = load_dataset(repo, split=kw.pop("split", "train"), streaming=True, **kw)
    texts = []
    for i, ex in enumerate(ds):
        if i >= num_docs:
            break
        texts.append(ex["text"])
    save(Dataset.from_dict({"text": texts}), os.path.join(root, out_name), out_name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out_root", default="data/eval")
    ap.add_argument("--num_docs", type=int, default=500)
    ap.add_argument("--only", default="", help="comma-separated subset to (re)build")
    args = ap.parse_args()
    os.makedirs(args.out_root, exist_ok=True)

    # Each dataset is independent: a failure (gated repo, dead loader script)
    # must not cost us the ones that did work; rerun with --only to retry.
    jobs = [
        ("wikitext", lambda: prep_wikitext(args.out_root)),
        ("lambada", lambda: prep_lambada(args.out_root)),
        ("c4", lambda: prep_stream_text(args.out_root, "allenai/c4", "c4_val", args.num_docs,
                                        name="en", split="validation")),
        ("openwebtext", lambda: prep_stream_text(args.out_root, "Skylion007/openwebtext", "owt_train",
                                                 args.num_docs, trust_remote_code=True)),
    ]
    if args.only:
        wanted = {s.strip() for s in args.only.split(",")}
        jobs = [j for j in jobs if j[0] in wanted]
    failed = []
    for name, fn in jobs:
        print(f"\n[prep] === {name} ===", flush=True)
        try:
            fn()
        except Exception as e:
            print(f"[prep] FAILED {name}: {type(e).__name__}: {e}", flush=True)
            failed.append(name)
    print(f"\n[prep] done. failed={failed or 'none'}", flush=True)
    if failed:
        sys.exit(1)


if __name__ == "__main__":
    main()

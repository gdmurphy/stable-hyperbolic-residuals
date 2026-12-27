"""Download English Wikipedia from HuggingFace and write BERT text shards.

Stage 1 of the pre-training data pipeline; stage 2 is ``create_pretraining_data.py``
(driven by ``scripts/prepare_pretraining_data.sh``), which turns each shard into HDF5.

Corpus: ``wikimedia/wikipedia`` snapshot ``20231101.en`` (all ~6.4M articles), one
document per article (``title\\ntext``), split into sentences with NLTK punkt, sentences
shorter than 5 whitespace tokens dropped. Output format is what
``create_pretraining_data.py`` expects: one sentence per line, a blank line between
documents. Articles are assigned to shards in contiguous, dataset-order ranges, so
the shard contents are deterministic for a given ``--num_shards``.

Usage:
    python scripts/prepare_text_shards.py --output_dir data/wiki/txt_shards \\
        --num_shards 500 --num_workers 32

Shards are written atomically (tmp + rename) and existing shards are skipped, so the
script is safe to re-run after a partial failure.
"""
import argparse
import os
import sys
from multiprocessing import Pool

# Import nltk before datasets/pyarrow: in some conda envs the reverse order loads the
# system libstdc++ first and nltk's sqlite3/ICU import then fails (CXXABI not found).
import nltk  # noqa: F401

HF_PATH, HF_NAME = "wikimedia/wikipedia", "20231101.en"
PREFIX = "wiki_shard"

# Set in the parent before forking, so workers share the memory-mapped arrow table.
_DS = None
_SENT_TOKENIZE = None


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_shards", type=int, default=500)
    p.add_argument("--num_workers", type=int, default=os.cpu_count() or 1)
    p.add_argument("--num_docs", type=int, default=0,
                   help="Cap on the number of articles (0 = all). For smoke tests only.")
    p.add_argument("--min_words", type=int, default=5,
                   help="Drop sentences shorter than this many whitespace tokens.")
    return p.parse_args()


def setup_nltk():
    """Ensure a punkt sentence tokenizer is present (downloaded once, in the parent)."""
    import nltk
    d = os.environ.get("NLTK_DATA") or os.path.expanduser("~/nltk_data")
    os.makedirs(d, exist_ok=True)
    if d not in nltk.data.path:
        nltk.data.path.insert(0, d)
    for pkg in ("punkt_tab", "punkt"):
        try:
            nltk.data.find(f"tokenizers/{pkg}")
            return
        except LookupError:
            pass
    print("punkt not found locally; downloading ...", flush=True)
    nltk.download("punkt_tab", download_dir=d, quiet=True)
    nltk.download("punkt", download_dir=d, quiet=True)
    nltk.data.find("tokenizers/punkt_tab")


def load_wiki():
    from datasets import load_dataset
    return load_dataset(HF_PATH, HF_NAME, split="train")


def doc_to_sentences(text, min_words):
    out = []
    for para in text.split("\n"):
        para = para.strip()
        if not para:
            continue
        for sent in _SENT_TOKENIZE(para):
            sent = sent.strip()
            if len(sent.split()) >= min_words:
                out.append(sent)
    return out


def _init_worker():
    global _DS, _SENT_TOKENIZE
    setup_nltk()
    from nltk.tokenize import sent_tokenize
    _SENT_TOKENIZE = sent_tokenize
    if _DS is None:          # only if not inherited via fork (e.g. spawn start method)
        _DS = load_wiki()


def write_shard(job):
    """Write one shard from a contiguous article range. Returns (path, n_docs, n_lines)."""
    shard_id, start, end, out_dir, min_words = job
    path = os.path.join(out_dir, f"{PREFIX}_{shard_id:05d}.txt")
    if os.path.exists(path):
        return (path, -1, -1)

    buf = []
    n_docs = 0
    for i in range(start, end):
        row = _DS[i]
        text = ((row.get("title") or "") + "\n" + (row.get("text") or "")).strip()
        sents = doc_to_sentences(text, min_words)
        if not sents:
            continue
        buf.extend(sents)
        buf.append("")                 # blank line = document boundary
        n_docs += 1

    tmp = path + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as fh:
        fh.write("\n".join(buf))
        if buf:
            fh.write("\n")
    os.replace(tmp, path)
    return (path, n_docs, len(buf))


def main():
    global _DS
    args = parse_args()
    os.makedirs(args.output_dir, exist_ok=True)

    setup_nltk()
    print(f"Loading {HF_PATH} {HF_NAME} (downloads ~20 GB on first run) ...", flush=True)
    _DS = load_wiki()
    total = len(_DS)
    limit = min(args.num_docs, total) if args.num_docs > 0 else total
    n = args.num_shards
    if limit // n == 0:
        raise SystemExit(f"--num_shards {n} exceeds {limit} documents")
    print(f"  {total:,} articles available, using {limit:,} -> {n} shards", flush=True)

    # Contiguous, non-overlapping ranges; the remainder goes to the first shards.
    jobs, cursor = [], 0
    base, rem = divmod(limit, n)
    for shard_id in range(n):
        take = base + (1 if shard_id < rem else 0)
        jobs.append((shard_id, cursor, cursor + take, args.output_dir, args.min_words))
        cursor += take
    assert cursor == limit

    todo = [j for j in jobs if not os.path.exists(
        os.path.join(args.output_dir, f"{PREFIX}_{j[0]:05d}.txt"))]
    print(f"  {len(jobs) - len(todo)} shards already present; {len(todo)} to write", flush=True)
    if not todo:
        return

    workers = max(1, min(args.num_workers, len(todo)))
    done = 0
    with Pool(workers, initializer=_init_worker) as pool:
        for path, n_docs, n_lines in pool.imap_unordered(write_shard, todo, chunksize=1):
            done += 1
            print(f"  [{done}/{len(todo)}] {os.path.basename(path)}  "
                  f"({n_docs} docs, {n_lines} lines)", flush=True)

    shards = [f for f in os.listdir(args.output_dir)
              if f.startswith(PREFIX) and f.endswith(".txt")]
    nbytes = sum(os.path.getsize(os.path.join(args.output_dir, f)) for f in shards)
    print(f"Done. {len(shards)} shards, {nbytes / 2**30:.1f} GiB in {args.output_dir}", flush=True)


if __name__ == "__main__":
    sys.exit(main())

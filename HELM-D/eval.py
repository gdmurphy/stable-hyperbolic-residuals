"""Held-out perplexity for one trained model.

    python eval.py --run helm_d_2x_tangentattnres --ckpt <ckpt_dir>/StepN.pt --out results/helm_d_2x_tangentattnres.json

The model config (HELM-D arch/residual, or Euclidean size/residual) is taken from the run
name (see runs.py). Reports token-level perplexity -- exp of the mean per-token NLL under
the Llama-3.1 tokenizer -- on WikiText-103 (test), LAMBADA (OpenAI variant, test), C4 (en,
validation) and OpenWebText, using the local copies written by prep_eval_data.py. The
field is called `byte_ppl` for historical reasons; it is per token, not per byte.
"""
from __future__ import annotations
import argparse, json, math, os, sys
import torch
import torch.nn.functional as F

from runs import RUNS, EUC_DIMS, HELM_D_ARCH

EVAL_DATA_ROOT = os.environ.get("EVAL_DATA_ROOT", "data/eval")


def _local(name):
    from datasets import load_from_disk
    path = os.path.join(EVAL_DATA_ROOT, name)
    if not os.path.isdir(path):
        raise FileNotFoundError(f"missing local dataset {path}; run prep_eval_data.py")
    return load_from_disk(path)


class _EucLogitsOnly(torch.nn.Module):
    """DeepseekV3 returns (logits, indices, scores); the metrics expect bare logits."""

    def __init__(self, inner):
        super().__init__()
        self.inner = inner

    def forward(self, tokens, **kwargs):
        return self.inner(tokens, **kwargs)[0]


def build_model(run, vocab_size, max_seq_len):
    r = RUNS[run]
    if r["model"] == "helm_d":
        from helm.hypercore.manifolds import Lorentz
        from helm.modules.helm_d import LTransformerDecoder
        arch = r["arch"] if "arch" in r else HELM_D_ARCH[r["scale"]]
        return LTransformerDecoder(Lorentz(1.0), Lorentz(1.0), Lorentz(1.0), arch,
                                   vocab_size, max_seq_len, residual=r["residual"], uniform=r.get("uniform", False))
    import euc_deepseek
    # Everything but the four scaled knobs is left at DeepSeekModelArgs' defaults,
    # which are exactly the training config.
    margs = euc_deepseek.DeepSeekModelArgs(max_seq_len=max_seq_len, vocab_size=vocab_size,
                                           attnres=r["attnres"], **EUC_DIMS[r["scale"]])
    return _EucLogitsOnly(euc_deepseek.DeepseekV3(margs))


@torch.no_grad()
def rolling_byte_ppl(model, tok, device, max_seq_len, text, max_tokens=400000):
    ids = tok.encode(text, add_special_tokens=False)[:max_tokens]
    stride = max_seq_len // 2
    nll_sum = 0.0; n_tokens = 0
    for start in range(0, len(ids) - 1, stride):
        window = ids[start: start + max_seq_len]
        if len(window) < 2: break
        inp = torch.tensor([window], dtype=torch.long, device=device)
        logits = model(inp)[0].float()
        targets = torch.tensor(window[1:], dtype=torch.long, device=device)
        log_probs = F.log_softmax(logits[:-1], dim=-1)
        ll = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        skip = stride if start > 0 else 0
        keep = ll[skip:]
        nll_sum += float(-keep.sum().item()); n_tokens += int(keep.numel())
    return {"byte_ppl": math.exp(nll_sum / max(1, n_tokens)), "n_tokens": n_tokens}


@torch.no_grad()
def lambada_byte_ppl(model, tok, device, max_seq_len, num_items=2000):
    ds = _local("lambada_test")
    nll_sum = 0.0; n_tokens = 0; seen = 0
    for ex in ds:
        if seen >= num_items: break
        ids = tok.encode(ex["text"], add_special_tokens=False)
        if len(ids) < 2 or len(ids) > max_seq_len: continue
        inp = torch.tensor([ids], dtype=torch.long, device=device)
        logits = model(inp)[0].float()
        targets = torch.tensor(ids[1:], dtype=torch.long, device=device)
        log_probs = F.log_softmax(logits[:-1], dim=-1)
        ll = log_probs.gather(-1, targets.unsqueeze(-1)).squeeze(-1)
        nll_sum += float(-ll.sum().item()); n_tokens += int(ll.numel()); seen += 1
    return {"byte_ppl": math.exp(nll_sum / max(1, n_tokens)),
            "n_tokens": n_tokens, "seen": seen}


def load_c4(num_docs):
    return "\n\n".join(_local("c4_val")["text"][:num_docs])


def load_owt(num_docs):
    return "\n\n".join(_local("owt_train")["text"][:num_docs])


def load_wikitext(num_docs):
    return "\n\n".join(_local("wikitext_test")["text"][:num_docs * 10])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, choices=list(RUNS))
    ap.add_argument("--ckpt", required=True, help="StepN.pt written by train.py / euc_deepseek.py")
    ap.add_argument("--out", required=True, help="output JSON")
    ap.add_argument("--max_seq_len", type=int, default=2048)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B", token=os.environ.get("HF_TOKEN"))
    tok.pad_token = tok.eos_token

    state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    sd = state.get("model_state_dict", state)
    sd = {k[len("module."):] if k.startswith("module.") else k: v for k, v in sd.items()}
    euclidean = RUNS[args.run]["model"] == "euc"
    vocab_size = sd["embed.weight"].shape[0] if euclidean else sd["mapping.weight"].shape[0]

    model = build_model(args.run, vocab_size, args.max_seq_len)
    # Strict: a checkpoint from a different size or residual must not be scored as a
    # partly random model.
    (model.inner if euclidean else model).load_state_dict(sd, strict=True)
    model.to(args.device).eval()

    out = {"run": args.run, "ckpt": args.ckpt, "global_step": state.get("global_step")}
    for name, fn in [
        ("wikitext", lambda: rolling_byte_ppl(model, tok, args.device, args.max_seq_len, load_wikitext(500))),
        ("lambada", lambda: lambada_byte_ppl(model, tok, args.device, args.max_seq_len)),
        ("c4", lambda: rolling_byte_ppl(model, tok, args.device, args.max_seq_len, load_c4(500))),
        ("openwebtext", lambda: rolling_byte_ppl(model, tok, args.device, args.max_seq_len, load_owt(500))),
    ]:
        print(f"[eval] {name} ...", flush=True)
        out[name] = fn()
        print(f"  -> {out[name]['byte_ppl']:.2f}", flush=True)

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[eval] wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()

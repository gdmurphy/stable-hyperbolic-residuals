"""The training runs, in one place (the 20-run grid plus the scaling config).

    python runs.py list            # every run name
    python runs.py args <run>      # the model/optimiser flags scripts/train.sh passes
    python runs.py entry <run>     # train.py or euc_deepseek.py

Run names: helm_d_{1x,2x}_<residual>[_unif], euc_deepseek_{1x,2x}[_attnres], and the
scaling config helm_d_8x_L34_tangentattnres.
"""
import sys

HELM_D_ARCH = {"1x": "L6_W390_A6", "2x": "L6_W780_A12"}
EUC_DIMS = {  # dim, inter_dim, moe_inter_dim, n_heads; everything else held fixed
    "1x": dict(dim=384, inter_dim=1536, moe_inter_dim=768, n_heads=6),
    "2x": dict(dim=768, inter_dim=3072, moe_inter_dim=1536, n_heads=12),
}

# residual -> display label
HELM_D_RESIDUALS = {
    "mobius": "Möbius addition",
    "spacelike": "Space-like addition",
    "lresnet": "LResNet",
    "tangentres": "TangentRes",
    "lattnres": "LAttnRes",
    "tangentattnres": "TangentAttnRes",
}

def _build():
    runs = {}
    for scale in ("1x", "2x"):
        for attnres in (False, True):
            name = f"euc_deepseek_{scale}" + ("_attnres" if attnres else "")
            runs[name] = dict(model="euc", scale=scale, attnres=attnres,
                              label=f"DeepSeek-V3{'-AttnRes' if attnres else ''} {scale}")
    for scale in ("1x", "2x"):
        for residual, label in HELM_D_RESIDUALS.items():
            runs[f"helm_d_{scale}_{residual}"] = dict(
                model="helm_d", scale=scale, residual=residual, uniform=False, label=f"{label} {scale}")
        for residual in ("lattnres", "tangentattnres"):
            runs[f"helm_d_{scale}_{residual}_unif"] = dict(
                model="helm_d", scale=scale, residual=residual, uniform=True,
                label=f"{HELM_D_RESIDUALS[residual]} {scale} (uniform)")
    return runs


RUNS = _build()

# Scaling config: 8x width (W3120, 48 heads of 65) and 34 layers, TangentAttnRes,
# 6,091,348,877 params. Same recipe as the grid (lr 4e-4, 3% warm-up, global batch
# 128 x 2048 tokens) plus per-block activation checkpointing (--grad_checkpoint, needed
# to fit). The fp32 attention value centroid (--attn_value_centroid_fp32) is now on by
# default for every HELM-D run.
SCALING_RUNS = {
    "helm_d_8x_L34_tangentattnres": dict(
        model="helm_d", arch="L34_W3120_A48", residual="tangentattnres",
        extra=["--grad_checkpoint", "True"],
        label="TangentAttnRes 8x width, 34 layers (6.09B)"),
}
RUNS.update(SCALING_RUNS)


def train_args(name):
    r = RUNS[name]
    if name in SCALING_RUNS:
        return ["--arch", r["arch"], "--residual", r["residual"],
                "--lr", "4e-4", "--warm_up_ratio", "0.03"] + r["extra"]
    if r["model"] == "helm_d":
        a = ["--arch", HELM_D_ARCH[r["scale"]], "--residual", r["residual"],
             "--lr", "4e-4", "--warm_up_ratio", "0.03"]
        if r["uniform"]:
            a += ["--uniform", "True"]
        return a
    d = EUC_DIMS[r["scale"]]
    a = ["--dim", d["dim"], "--inter_dim", d["inter_dim"], "--moe_inter_dim", d["moe_inter_dim"],
         "--n_heads", d["n_heads"], "--lr", "2e-4", "--warm_up_ratio", "0.06"]
    if r["attnres"]:
        a += ["--euc_attnres", "True"]
    return [str(x) for x in a]


def entrypoint(name):
    return "train.py" if RUNS[name]["model"] == "helm_d" else "euc_deepseek.py"


if __name__ == "__main__":
    cmd = sys.argv[1] if len(sys.argv) > 1 else "list"
    if cmd == "list":
        print("\n".join(RUNS))
    elif cmd in ("args", "entry"):
        if len(sys.argv) < 3 or sys.argv[2] not in RUNS:
            sys.exit(f"unknown run {sys.argv[2:]!r}; see `python runs.py list`")
        print(" ".join(train_args(sys.argv[2])) if cmd == "args" else entrypoint(sys.argv[2]))
    else:
        sys.exit(__doc__)

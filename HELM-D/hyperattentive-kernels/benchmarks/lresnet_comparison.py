"""LResNet-baseline comparison: op-level fwd+bwd and full training step.

Everything is measured back-to-back in ONE process on ONE GPU so the ratios
never mix runs.

PART 1 (op level) compares the residual operators in isolation at the HELM-D 2x
canonical shape. Note the comparison is deliberately not input-matched: LResNet
reads TWO vectors while the routed residuals read the whole K-vector stack.
That IS the cost of the method, and it is the same framing as the forward-only
table.

PART 2 (training step) swaps residuals inside the hyperbolic BERT and times a
complete step: forward + loss + backward + optimizer.step(). The baseline there
is the model's default residual path (LinearActivation, the
ambient-sum-plus-renormalise LResNet analogue) -- this BERT has no HELM LResNet
module.

Two adapters are needed and are built here rather than in the published kernels:
  * the BERT's routed residual is LAttnResMT, not HELM's LAttnRes. Its
    `mid_point` normalisation is |<ave,ave>_L|^(1/2) clamped at 1e-8, which is
    exactly the kernel's centroid with c=1, tau=1, eps=1e-8; only the parameter
    layout differs (Linear(dim,1) on the full width).
  * LAttnResMT.forward takes the stacked tensor alone, with no end_idx.
"""
import argparse, copy, json, sys
import torch
import torch.nn as nn

import _refpaths
_refpaths.add('HELM_PATH', 'HYPERBOLIC_LLM_PATH')

# hyperbolic BERT side
from modeling import (BertModel, BertConfig, TangentResidual, TangentAttnRes,
                      LAttnResMT)
from manifolds import Lorentz as BertLorentz
# HELM side (the paper's LResNet baseline and its LAttnRes)
from helm.hypercore.nn.conv.conv_util_layers import LResNet, LAttnRes
from helm.hypercore.manifolds.lorentzian import Lorentz as HelmLorentz

from kernels import TritonTangentResidual
from kernels import TritonTangentAttnResFull as TritonTAR
from kernels import TritonLAttnResFull, lattnres_triton
from kernels.baseline_residuals import SpaceAddition, MobiusAddition, selftest

import os
CFG = os.path.join(os.environ['HYPERBOLIC_LLM_PATH'], 'bert_base_2x.json')


def bench(fn, warmup, iters):
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    ts = []
    for _ in range(iters):
        s, e = torch.cuda.Event(True), torch.cuda.Event(True)
        torch.cuda.synchronize(); s.record(); fn(); e.record(); torch.cuda.synchronize()
        ts.append(s.elapsed_time(e))
    t = torch.tensor(ts)
    return t.mean().item(), t.std().item()


def on_manifold(shape, dev, dtype, scale=0.1, k=1.0, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    s = torch.randn(*shape, device=dev, generator=g, dtype=torch.float64) * scale
    t = (s.pow(2).sum(-1, keepdim=True) + k).sqrt()
    return torch.cat([t, s], dim=-1).to(dtype)


def tangent_stack(B, S, K, D, dev, dtype, scale=0.1, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    sp = torch.randn(B, S, K, D - 1, device=dev, generator=g,
                     dtype=torch.float64) * scale
    z = torch.zeros(B, S, K, 1, device=dev, dtype=torch.float64)
    return torch.cat([z, sp], dim=-1).to(dtype)


# ---------------------------------------------------------------- PART 1
def part1(a, res):
    dev, dt = 'cuda', torch.float32
    B, S, K, D = a.batch_op, a.seq_op, a.K, a.dim
    Ds = D - 1
    print(f'PART 1  op-level fwd+bwd   B={B} S={S} K={K} D={D} fp32')
    print(f'        {a.warmup_op} warmup + {a.iters_op} timed, one process\n')
    hman, bman = HelmLorentz(c=1.0), BertLorentz(k=1.0)
    out = {}

    # --- LResNet baseline (pairwise) ---
    x = on_manifold((B, S, Ds), dev, dt, seed=1)
    y = on_manifold((B, S, Ds), dev, dt, seed=2)
    lres = LResNet(hman).to(dev).to(dt)

    def step_pair(mod):
        xx = x.detach().clone().requires_grad_(True)
        yy = y.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        mod(xx, yy).pow(2).sum().backward()

    out['LResNet'] = bench(lambda: step_pair(lres), a.warmup_op, a.iters_op)

    # --- the two additional baselines, on the same manifold as LResNet ---
    out['SpaceAddition'] = bench(lambda: step_pair(SpaceAddition(hman)),
                                 a.warmup_op, a.iters_op)
    out['MobiusAddition'] = bench(lambda: step_pair(MobiusAddition(hman)),
                                  a.warmup_op, a.iters_op)

    # --- TangentResidual, PyTorch and Triton (pairwise) ---
    tres_ref = TangentResidual(bman)
    out['TangentResidual (PyTorch)'] = bench(lambda: step_pair(tres_ref),
                                             a.warmup_op, a.iters_op)
    tres = TritonTangentResidual(bman)
    out['TangentResidual'] = bench(lambda: step_pair(tres), a.warmup_op, a.iters_op)

    # --- TangentAttnRes Triton (tangent stack) ---
    ts = tangent_stack(B, S, K, D, dev, dt, seed=3)
    ref_ta = TangentAttnRes(bman, D).to(dev).to(dt)
    with torch.no_grad():
        ref_ta.weight.weight.normal_(std=0.05); ref_ta.weight.bias.normal_(std=0.05)
    tri_ta = TritonTAR(bman, D).to(dev).to(dt).load_from(ref_ta)

    def step_stack(mod, stack, two_arg=True):
        xx = stack.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        o = mod(xx, xx.shape[-2]) if two_arg else mod(xx)
        o.pow(2).sum().backward()

    out['TangentAttnRes (PyTorch)'] = bench(lambda: step_stack(ref_ta, ts),
                                            a.warmup_op, a.iters_op)
    out['TangentAttnRes'] = bench(lambda: step_stack(tri_ta, ts),
                                  a.warmup_op, a.iters_op)

    # --- LAttnRes Triton (manifold stack) ---
    ls = on_manifold((B, S, K, Ds), dev, dt, seed=4)
    ref_la = LAttnRes(hman, Ds, num_heads=1).to(dev).to(dt)
    with torch.no_grad():
        ref_la.weight_proj.weight.normal_(std=0.05)
        ref_la.weight_proj.bias.normal_(std=0.05)
    tri_la = TritonLAttnResFull(hman, Ds).to(dev).to(dt).load_from(ref_la)
    out['LAttnRes (PyTorch)'] = bench(lambda: step_stack(ref_la, ls),
                                      a.warmup_op, a.iters_op)
    out['LAttnRes'] = bench(lambda: step_stack(tri_la, ls), a.warmup_op, a.iters_op)

    base = out['LResNet'][0]
    print(f'{"Method":28s} {"fwd+bwd (ms)":>14} {"std %":>8} {"vs LResNet":>12}')
    rows = {}
    for k_ in ('LResNet', 'SpaceAddition', 'MobiusAddition',
               'TangentResidual (PyTorch)', 'TangentResidual',
               'LAttnRes (PyTorch)', 'LAttnRes',
               'TangentAttnRes (PyTorch)', 'TangentAttnRes'):
        m, s = out[k_]
        print(f'{k_:28s} {m:14.4f} {100*s/m:8.2f} {m/base:11.2f}x')
        rows[k_] = dict(ms=m, std=s, std_pct=100 * s / m, vs_lresnet=m / base)
    res['part1'] = dict(shape=dict(batch=B, seq=S, K=K, dim=D), rows=rows)
    print()


# ---------------------------------------------------------------- PART 2
def build(mode, dev):
    cfg = BertConfig.from_json_file(CFG)
    cfg.use_lattn_residual = (mode == 'lattnres')
    cfg.use_tangent_attn_residual = (mode == 'tangentattn')
    # SpaceAddition and MobiusAddition have the same forward(x, y) signature as
    # TangentResidual, so they are swapped into that call path rather than
    # needing their own branch in the model.
    cfg.use_tangent_residual = mode in ('tangentres', 'space', 'mobius')
    cfg.output_all_encoded_layers = False
    torch.manual_seed(0)
    return BertModel(cfg).to(dev), cfg


class TritonLAttnResMT(nn.Module):
    """Kernel adapter for the BERT's LAttnResMT.

    mid_point normalises by |<ave,ave>_L|^(1/2) clamped at 1e-8 and applies no
    curvature factor, i.e. exactly the kernel's centroid with c=1, tau=1,
    eps=1e-8. Parameters are SHARED with the reference module (not copied), so
    the two models are numerically the same model.
    """

    def __init__(self, ref):
        super().__init__()
        self.weight = ref.weight

    def forward(self, all_outputs):
        return lattnres_triton(all_outputs, self.weight.weight,
                               self.weight.bias, tau=1.0, c=1.0, eps=1e-8)


def swap_triton(model, mode):
    n = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if mode == 'tangentres' and isinstance(child, TangentResidual):
                setattr(mod, name, TritonTangentResidual(child.manifold)); n += 1
            elif mode == 'tangentattn' and isinstance(child, TangentAttnRes):
                new = TritonTAR(child.manifold, child.weight.in_features).to(
                    child.weight.weight.device).to(child.weight.weight.dtype)
                new.weight = child.weight            # share parameters
                setattr(mod, name, new); n += 1
            elif mode == 'lattnres' and isinstance(child, LAttnResMT):
                setattr(mod, name, TritonLAttnResMT(child)); n += 1
            elif mode == 'space' and isinstance(child, TangentResidual):
                setattr(mod, name, SpaceAddition(child.manifold)); n += 1
            elif mode == 'mobius' and isinstance(child, TangentResidual):
                setattr(mod, name, MobiusAddition(child.manifold)); n += 1
    return n


def widest(o):
    flat = []
    def rec(x):
        if isinstance(x, (tuple, list)):
            for y in x: rec(y)
        elif torch.is_tensor(x) and x.is_floating_point():
            flat.append(x)
    rec(o)
    return max(flat, key=lambda t: t.numel())


def part2(a, res):
    dev = 'cuda'
    print(f'PART 2  full training step (fwd + loss + bwd + optimizer.step)')
    print(f'        batch {a.batch} x seq {a.seq}, fp32, warmed {a.warm} steps')
    print(f'        {a.warmup} warmup + {a.iters} timed\n')
    out, notes = {}, {}

    for label, mode in (('LResNet baseline', 'baseline'),
                        ('SpaceAddition', 'space'),
                        ('MobiusAddition', 'mobius'),
                        ('TangentResidual', 'tangentres'),
                        ('TangentAttnRes', 'tangentattn'),
                        ('LAttnRes', 'lattnres')):
        model, cfg = build(mode, dev)
        model.train()
        ids = torch.randint(0, cfg.vocab_size, (a.batch, a.seq), device=dev)
        tt, am = torch.zeros_like(ids), torch.ones_like(ids)
        head = nn.Linear(cfg.hidden_size, cfg.vocab_size).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                                lr=1e-4)
        lossf = nn.CrossEntropyLoss()

        def train_step():
            opt.zero_grad(set_to_none=True)
            h = widest(model(ids, tt, am))
            loss = lossf(head(h.float()).reshape(-1, cfg.vocab_size), ids.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

        for _ in range(a.warm):
            train_step()

        n_sw = 0
        if mode != 'baseline':
            n_sw = swap_triton(model, mode)
            if n_sw == 0:
                notes[label] = 'NO SWAP PERFORMED - kernel not applied'
                print(f'  {label}: WARNING no modules swapped')
        m, s = bench(train_step, a.warmup, a.iters)
        out[label] = (m, s, n_sw)
        print(f'  {label:20s} {m:9.3f} +/- {s:.3f} ms   ({n_sw} sites swapped)')
        del model, head, opt
        torch.cuda.empty_cache()

    base = out['LResNet baseline'][0]
    print(f'\n{"Method":24s} {"step (ms)":>11} {"std %":>8} {"vs LResNet":>12}')
    rows = {}
    for k_ in ('LResNet baseline', 'SpaceAddition', 'MobiusAddition',
               'TangentResidual', 'TangentAttnRes', 'LAttnRes'):
        m, s, n = out[k_]
        print(f'{k_:24s} {m:11.3f} {100*s/m:8.2f} {m/base:11.2f}x')
        rows[k_] = dict(ms=m, std=s, std_pct=100 * s / m, vs_lresnet=m / base,
                        sites_swapped=n)
    res['part2'] = dict(batch=a.batch, seq=a.seq, warm_steps=a.warm, rows=rows,
                        notes=notes)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch-op', type=int, default=16)
    ap.add_argument('--seq-op', type=int, default=2048)
    ap.add_argument('--K', type=int, default=13)
    ap.add_argument('--dim', type=int, default=781)
    ap.add_argument('--warmup-op', type=int, default=100)
    ap.add_argument('--iters-op', type=int, default=500)
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seq', type=int, default=512)
    ap.add_argument('--warm', type=int, default=300)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--out', default='raw/lresnet_comparison.json')
    a = ap.parse_args()
    res = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__}
    print(f'GPU={res["gpu"]}  torch={res["torch"]}\n')
    print('PART 0  baseline reference sanity (fp64, fwd+bwd, on-manifold)')
    res['selftest'] = selftest(HelmLorentz(c=1.0))
    print()
    part1(a, res)
    part2(a, res)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()

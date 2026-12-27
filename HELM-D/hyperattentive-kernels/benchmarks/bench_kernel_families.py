"""Part 6e: HELM-variant kernels vs BERT-variant kernels at one shape.

The two families implement different `lmath` conventions, so their OUTPUTS are
not comparable -- only their cost is. Both are timed on identical tensors at the
HELM-D 2x deepest-site shape so the comparison is like-for-like; the earlier
BERT-side figures were taken at a different batch size and cannot be differenced
against the HELM run directly.

The brief's threshold: investigate if a HELM kernel is >10% slower than its BERT
counterpart.
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from kernels.tangentres_triton_helm import tangentres_helm_triton
from kernels.tangentattnres_triton_helm import tangentattnres_helm_triton
from kernels.tangentres_triton_bwd import tangentres_triton
from kernels.tangentattnres_triton_bwd import tangentattnres_triton
from kernels.lattnres_triton_bwd import lattnres_triton

from bench_helm_d_unified import bench


def points(shape, dev, scale=0.1, seed=0):
    g = torch.Generator(device=dev).manual_seed(seed)
    s = torch.randn(*shape, device=dev, generator=g) * scale
    t = (s.pow(2).sum(-1, keepdim=True) + 1.0).sqrt()
    return torch.cat([t, s], -1)


def tangents(shape, dev, scale=0.1, seed=0):
    p = points(shape, dev, scale, seed)
    a = p[..., :1].clamp_min(1.0 + 1e-6)
    return torch.cat([torch.zeros_like(a), torch.acosh(a) * p[..., 1:] /
                      p[..., 1:].norm(dim=-1, keepdim=True).clamp_min(1e-9)], -1)


def timed(fn, warmup, iters):
    st = bench(fn, warmup, iters)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--dim', type=int, default=780)
    ap.add_argument('--k', type=int, default=13)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--out', default='raw/kernel_families.json')
    a = ap.parse_args()
    dev = 'cuda'
    D = a.dim + 1
    res = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
           'shape': dict(batch=a.batch, seq=a.seq, D=D, K=a.k)}
    print(f'GPU={res["gpu"]}  shape=({a.batch}, {a.seq}, [{a.k},] {D})\n')

    x = points((a.batch, a.seq, a.dim), dev, seed=1)
    y = points((a.batch, a.seq, a.dim), dev, seed=2)
    st_t = tangents((a.batch, a.seq, a.k, a.dim), dev, seed=3)
    st_p = points((a.batch, a.seq, a.k, a.dim), dev, seed=4)
    w = torch.randn(1, D, device=dev).mul_(0.05)
    b = torch.randn(1, device=dev).mul_(0.05)

    def pair_step(fn, *args):
        def step():
            ins = [t.clone().requires_grad_(True) if torch.is_tensor(t) and
                   t.is_floating_point() else t for t in args]
            out = fn(*ins)
            out.backward(torch.ones_like(out))
        return step

    rows = {}
    cases = [
        ('TangentResidual', 'HELM', pair_step(lambda p, q: tangentres_helm_triton(p, q, 1.0), x, y)),
        ('TangentResidual', 'BERT', pair_step(lambda p, q: tangentres_triton(p, q, 1.0), x, y)),
        ('TangentAttnRes', 'HELM', pair_step(lambda s, ww, bb: tangentattnres_helm_triton(s, ww, bb, 1.0), st_t, w, b)),
        ('TangentAttnRes', 'BERT', pair_step(lambda s, ww, bb: tangentattnres_triton(s, ww, bb, 1.0), st_t, w, b)),
        # one kernel serves both conventions; timed twice as a control
        ('LAttnRes', 'shared', pair_step(lambda s, ww, bb: lattnres_triton(s, ww, bb, 1.0, 1.0), st_p, w, b)),
    ]
    for label, fam, step in cases:
        st = timed(step, a.warmup, a.iters)
        rows[f'{label}/{fam}'] = st
        print(f'  {label:16s} {fam:7s} {st["ms"]:8.4f} +/- {st["std"]:.4f} ms  med={st["median"]:.4f}')

    print()
    flagged = []
    for label in ('TangentResidual', 'TangentAttnRes'):
        h = rows[f'{label}/HELM']['median']
        bt = rows[f'{label}/BERT']['median']
        ratio = h / bt
        rows[f'{label}/ratio_helm_over_bert'] = ratio
        note = '  *** >10% SLOWER -- investigate ***' if ratio > 1.10 else ''
        if note:
            flagged.append(label)
        print(f'  {label:16s} HELM/BERT = {ratio:.4f} ({100*(ratio-1):+.1f}%){note}')
    res['rows'] = rows
    res['flagged'] = flagged
    json.dump(res, open(a.out, 'w'), indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()

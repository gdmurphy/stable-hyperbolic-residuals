"""Forward+backward wall clock: Triton kernels vs the PyTorch references.

Times a full fwd+bwd step of each residual operator in isolation at the HELM-D
2x canonical shape. Uses torch.cuda.Event with an explicit synchronize around
every iteration, after a warmup, and reports the standard deviation so a noisy
run is visible rather than averaged away.

Usage:
    export HELM_PATH=... HYPERBOLIC_LLM_PATH=...
    python benchmarks/fwdbwd_bench.py --out results/fwdbwd_bench.json
"""
import argparse, json
import torch

import _refpaths
_refpaths.add('HELM_PATH', 'HYPERBOLIC_LLM_PATH')

from modeling import TangentResidual, TangentAttnRes
from manifolds import Lorentz as TangentLorentz
from helm.hypercore.nn.conv.conv_util_layers import LAttnRes
from helm.hypercore.manifolds.lorentzian import Lorentz as HelmLorentz

from kernels import (TritonTangentResidual, TritonTangentAttnResFull,
                     TritonLAttnResFull)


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--K', type=int, default=13)
    ap.add_argument('--dim', type=int, default=781, help='full Lorentz width')
    ap.add_argument('--warmup', type=int, default=50)
    ap.add_argument('--iters', type=int, default=200)
    ap.add_argument('--out', default='results/fwdbwd_bench.json')
    a = ap.parse_args()
    dev, dt = 'cuda', torch.float32
    B, S, K, D = a.batch, a.seq, a.K, a.dim
    Ds = D - 1
    res = {'gpu': torch.cuda.get_device_name(0), 'torch': torch.__version__,
           'batch': B, 'seq': S, 'K': K, 'dim': D, 'dtype': 'fp32'}
    print(f'GPU={res["gpu"]}  B={B} S={S} K={K} D={D} fp32\n')

    def report(name, m_ref, s_ref, m_tri, s_tri):
        res[name] = dict(pytorch_ms=m_ref, pytorch_std=s_ref,
                         triton_ms=m_tri, triton_std=s_tri,
                         speedup=m_ref / m_tri)
        print(f'{name:16s} PyTorch {m_ref:8.4f} +/- {s_ref:.4f} ms   '
              f'Triton {m_tri:8.4f} +/- {s_tri:.4f} ms   {m_ref/m_tri:.2f}x')

    # ---- TangentResidual (pairwise, no stack) ----
    tman = TangentLorentz(k=1.0)
    x = on_manifold((B, S, Ds), dev, dt, seed=1)
    y = on_manifold((B, S, Ds), dev, dt, seed=2)
    ref, tri = TangentResidual(tman), TritonTangentResidual(tman)

    def step_pair(mod):
        xx = x.detach().clone().requires_grad_(True)
        yy = y.detach().clone().requires_grad_(True)
        mod(xx, yy).pow(2).sum().backward()

    report('TangentResidual', *bench(lambda: step_pair(ref), a.warmup, a.iters),
           *bench(lambda: step_pair(tri), a.warmup, a.iters))

    # ---- TangentAttnRes (tangent stack) ----
    ts = tangent_stack(B, S, K, D, dev, dt, seed=3)
    ref2 = TangentAttnRes(tman, D).to(dev).to(dt)
    with torch.no_grad():
        ref2.weight.weight.normal_(std=0.05); ref2.weight.bias.normal_(std=0.05)
    tri2 = TritonTangentAttnResFull(tman, D).to(dev).to(dt).load_from(ref2)

    def step_stack(mod, stack):
        xx = stack.detach().clone().requires_grad_(True)
        mod.zero_grad(set_to_none=True)
        mod(xx, xx.shape[-2]).pow(2).sum().backward()

    report('TangentAttnRes', *bench(lambda: step_stack(ref2, ts), a.warmup, a.iters),
           *bench(lambda: step_stack(tri2, ts), a.warmup, a.iters))

    # ---- LAttnRes (manifold stack) ----
    hman = HelmLorentz(c=1.0)
    ls = on_manifold((B, S, K, Ds), dev, dt, seed=4)
    ref3 = LAttnRes(hman, Ds, num_heads=1).to(dev).to(dt)
    with torch.no_grad():
        ref3.weight_proj.weight.normal_(std=0.05); ref3.weight_proj.bias.normal_(std=0.05)
    tri3 = TritonLAttnResFull(hman, Ds).to(dev).to(dt).load_from(ref3)
    report('LAttnRes', *bench(lambda: step_stack(ref3, ls), a.warmup, a.iters),
           *bench(lambda: step_stack(tri3, ls), a.warmup, a.iters))

    json.dump(res, open(a.out, 'w'), indent=1)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()

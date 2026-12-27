"""fp64 gradcheck for all three forward+backward kernels.

Each kernel is checked two ways:
  V1  torch.autograd.gradcheck in fp64 -- the Jacobian against finite differences
  V2  analytical gradients against the PyTorch REFERENCE's own autograd, which
      is the stronger test: it pins the Jacobian to the reference's actual
      computational path rather than to a merely self-consistent one.

Usage:
    export HELM_PATH=... HYPERBOLIC_LLM_PATH=...
    python benchmarks/gradcheck_all.py --out results/gradcheck_results.json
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
                     TritonLAttnResFull, tangentres_triton,
                     tangentattnres_triton, lattnres_triton)


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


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
    ap.add_argument('--out', default='results/gradcheck_results.json')
    a = ap.parse_args()
    dev = 'cuda'
    res = {'gpu': torch.cuda.get_device_name(0),
           'torch': torch.__version__}
    import triton
    res['triton'] = triton.__version__
    print(f'GPU={res["gpu"]} torch={res["torch"]} triton={res["triton"]}\n')

    # ---------------- TangentResidual ----------------
    print('TangentResidual')
    tman = TangentLorentz(k=1.0)
    x = on_manifold((2, 3, 16), dev, torch.float64, seed=1).requires_grad_(True)
    y = on_manifold((2, 3, 16), dev, torch.float64, seed=2).requires_grad_(True)
    v1 = torch.autograd.gradcheck(lambda p, q: tangentres_triton(p, q, 1.0, 1e-8),
                                  (x, y), eps=1e-6, atol=1e-7, rtol=1e-5)
    ref = TangentResidual(tman)
    tri = TritonTangentResidual(tman)
    xa, ya = x.detach().clone().requires_grad_(True), y.detach().clone().requires_grad_(True)
    xb, yb = x.detach().clone().requires_grad_(True), y.detach().clone().requires_grad_(True)
    oa, ob = ref(xa, ya), tri(xb, yb)
    g = torch.randn_like(oa)
    oa.backward(g); ob.backward(g.clone())
    res['tangentres'] = dict(gradcheck=bool(v1), fwd=rel(ob, oa),
                             grad_x=rel(xb.grad, xa.grad), grad_y=rel(yb.grad, ya.grad))
    print(f'  gradcheck={v1}  fwd={res["tangentres"]["fwd"]:.3e}  '
          f'dx={res["tangentres"]["grad_x"]:.3e}  dy={res["tangentres"]["grad_y"]:.3e}\n')

    # ---------------- TangentAttnRes ----------------
    print('TangentAttnRes')
    D = 65
    xs = tangent_stack(2, 8, 7, D, dev, torch.float64, seed=4)
    ref2 = TangentAttnRes(tman, D).to(dev).to(torch.float64)
    with torch.no_grad():
        ref2.weight.weight.normal_(std=0.05); ref2.weight.bias.normal_(std=0.05)
    tri2 = TritonTangentAttnResFull(tman, D).to(dev).to(torch.float64).load_from(ref2)
    xg = xs.clone().requires_grad_(True)
    w = tri2.weight.weight.detach().clone().requires_grad_(True)
    b = tri2.weight.bias.detach().clone().requires_grad_(True)
    v1b = torch.autograd.gradcheck(
        lambda s, ww, bb: tangentattnres_triton(s, ww, bb, 1.0, 10.0, 1e-8),
        (xg, w, b), eps=1e-6, atol=1e-7, rtol=1e-5)
    xa = xs.clone().requires_grad_(True); xb = xs.clone().requires_grad_(True)
    oa = ref2(xa, xa.shape[-2]); ob = tri2(xb, xb.shape[-2])
    g = torch.randn_like(oa)
    oa.backward(g); ob.backward(g.clone())
    res['tangentattnres'] = dict(gradcheck=bool(v1b), fwd=rel(ob, oa),
                                 grad_stack=rel(xb.grad, xa.grad),
                                 grad_w=rel(tri2.weight.weight.grad,
                                            ref2.weight.weight.grad),
                                 grad_bias_abs=tri2.weight.bias.grad.abs().max().item())
    r = res['tangentattnres']
    print(f'  gradcheck={v1b}  fwd={r["fwd"]:.3e}  grad_stack={r["grad_stack"]:.3e}  '
          f'grad_w={r["grad_w"]:.3e}  |grad_bias|={r["grad_bias_abs"]:.3e}\n')

    # ---------------- LAttnRes ----------------
    print('LAttnRes')
    hman = HelmLorentz(c=1.0)
    Ds = 64
    stack = on_manifold((2, 8, 7, Ds), dev, torch.float64, seed=6)
    ref3 = LAttnRes(hman, Ds, num_heads=1).to(dev).to(torch.float64)
    with torch.no_grad():
        ref3.weight_proj.weight.normal_(std=0.05); ref3.weight_proj.bias.normal_(std=0.05)
    tri3 = TritonLAttnResFull(hman, Ds).to(dev).to(torch.float64).load_from(ref3)
    xg = stack.clone().requires_grad_(True)
    w = tri3.weight_proj.weight.detach().clone().requires_grad_(True)
    b = tri3.weight_proj.bias.detach().clone().requires_grad_(True)
    v1c = torch.autograd.gradcheck(
        lambda s, ww, bb: lattnres_triton(s, ww, bb, 1.0, 1.0, 1e-4),
        (xg, w, b), eps=1e-6, atol=1e-7, rtol=1e-5)
    xa = stack.clone().requires_grad_(True); xb = stack.clone().requires_grad_(True)
    oa = ref3(xa, xa.shape[-2]); ob = tri3(xb, xb.shape[-2])
    g = torch.randn_like(oa)
    oa.backward(g); ob.backward(g.clone())
    res['lattnres'] = dict(gradcheck=bool(v1c), fwd=rel(ob, oa),
                           grad_stack=rel(xb.grad, xa.grad),
                           grad_w=rel(tri3.weight_proj.weight.grad,
                                      ref3.weight_proj.weight.grad),
                           grad_bias_abs=tri3.weight_proj.bias.grad.abs().max().item())
    r = res['lattnres']
    print(f'  gradcheck={v1c}  fwd={r["fwd"]:.3e}  grad_stack={r["grad_stack"]:.3e}  '
          f'grad_w={r["grad_w"]:.3e}  |grad_bias|={r["grad_bias_abs"]:.3e}\n')

    allpass = all(res[k]['gradcheck'] for k in ('tangentres', 'tangentattnres', 'lattnres'))
    res['all_gradcheck_pass'] = allpass
    print(f'ALL GRADCHECK PASS: {allpass}')
    json.dump(res, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

"""One job, one timing function, all residual variants at the canonical shape.

Exists to remove the cross-run ratio in the paper table: previously the LResNet
baseline came from the LAttnRes job while TangentAttnRes came from its own, so the
"vs LResNet" column mixed two runs. Here every number is measured back to back in a
single process on a single GPU.

Recipe (identical for all five): 100 warmup, 500 timed iters, torch.cuda.Event,
bf16, B=16 S=2048 K=13, Lorentz width 781.

Note the two dim conventions: LAttnRes(man, 780) and TangentAttnRes(man, 781) both
operate on 781-wide vectors -- LAttnRes's arg is the SPACE dim, TangentAttnRes's is
the full width. LResNet takes the full width.
"""
import argparse, json, os, sys
import torch

# Point these at your checkouts of the two reference implementations.
sys.path.insert(0, os.environ.get('HELM_PATH', '../helm'))
sys.path.insert(0, os.environ.get('TANGENT_REF_PATH', '../tangent-attnres-ref'))
sys.path.insert(0, '.')

from helm.hypercore.nn.conv.conv_util_layers import LAttnRes, LResNet
from helm.hypercore.manifolds.lorentzian import Lorentz as HelmLorentz
from lattnres_triton import TritonLAttnRes

from modeling import TangentAttnRes
from manifolds import Lorentz as RefLorentz
from tangentattnres_triton import TritonTangentAttnRes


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


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--batch', type=int, default=16)
    ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--space', type=int, default=780)   # Lorentz width = space + 1
    ap.add_argument('--layers', type=int, default=6)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--out', default='raw/bench_all_three.json')
    a = ap.parse_args()

    dev, dt = 'cuda', torch.bfloat16
    B, S, Ds, K = a.batch, a.seq, a.space, 2 * a.layers + 1
    D = Ds + 1
    import triton
    print(f'GPU={torch.cuda.get_device_name(0)} torch={torch.__version__} '
          f'triton={triton.__version__}')
    print(f'canonical: B={B} S={S} width={D} K={K} dtype=bf16 '
          f'warmup={a.warmup} iters={a.iters}\n')

    torch.manual_seed(0)
    # (a) stack of valid Lorentz POINTS -- for LResNet and LAttnRes
    pts = torch.randn(B, S, K, D, device=dev, dtype=torch.float32) * 0.1
    pts[..., 0] = (pts[..., 1:].pow(2).sum(-1) + 1.0).sqrt()
    pts = pts.to(dt)
    x, y = pts[:, :, 0, :].contiguous(), pts[:, :, 1, :].contiguous()
    # (b) stack of TANGENT vectors (zero time component) -- for TangentAttnRes
    tan = torch.randn(B, S, K, D, device=dev, dtype=torch.float32) * 0.1
    tan[..., 0] = 0.0
    tan = tan.to(dt)

    hman, gman = HelmLorentz(c=1.0), RefLorentz(k=1.0)
    lres = LResNet(hman, D).to(dev).to(dt)
    la_pt = LAttnRes(hman, Ds, num_heads=1).to(dev).to(dt)
    la_tri = TritonLAttnRes(hman, Ds).to(dev).to(dt).load_from(la_pt)
    ta_pt = TangentAttnRes(gman, D).to(dev).to(dt)
    ta_tri = TritonTangentAttnRes(gman, D).to(dev).to(dt).load_from(ta_pt)

    cases = [
        ('LResNet (pairwise baseline)',   lambda: lres(x, y)),
        ('LAttnRes PyTorch',              lambda: la_pt(pts, K)),
        ('LAttnRes Triton',               lambda: la_tri(pts, K)),
        ('TangentAttnRes PyTorch',        lambda: ta_pt(tan, K)),
        ('TangentAttnRes Triton',         lambda: ta_tri(tan, K)),
    ]

    res = {}
    with torch.inference_mode():
        for name, fn in cases:
            m, s = bench(fn, a.warmup, a.iters)
            res[name] = dict(mean_ms=m, std_ms=s, std_pct=100 * s / m)

    base = res['LResNet (pairwise baseline)']['mean_ms']
    print(f'{"impl":<30} {"mean_ms":>9} {"std_ms":>8} {"std%":>6} {"vs LResNet":>11}')
    for name, _ in cases:
        r = res[name]
        print(f'{name:<30} {r["mean_ms"]:9.4f} {r["std_ms"]:8.4f} '
              f'{r["std_pct"]:5.1f}% {r["mean_ms"]/base:10.2f}x')
        r['vs_lresnet'] = r['mean_ms'] / base

    print(f'\nLAttnRes       PyTorch->Triton speedup: '
          f'{res["LAttnRes PyTorch"]["mean_ms"]/res["LAttnRes Triton"]["mean_ms"]:.2f}x')
    print(f'TangentAttnRes PyTorch->Triton speedup: '
          f'{res["TangentAttnRes PyTorch"]["mean_ms"]/res["TangentAttnRes Triton"]["mean_ms"]:.2f}x')

    json.dump(dict(gpu=torch.cuda.get_device_name(0), triton=triton.__version__,
                   B=B, S=S, width=D, K=K, warmup=a.warmup, iters=a.iters,
                   results=res), open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

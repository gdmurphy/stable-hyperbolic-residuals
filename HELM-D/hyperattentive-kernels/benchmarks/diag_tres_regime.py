"""Locate the input regime where the Triton TangentResidual departs from HELM.

Trains ONE model (the PyTorch reference) so both arms see an identical, healthy
trajectory. At every step the deepest site's real inputs are captured and fed
through both the reference module and the Triton module, comparing forward
output and input gradients. This separates "the kernel is wrong somewhere" from
"the kernel destabilises training", and reports the magnitudes at which it
happens.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_helm_root = os.environ.get('HELM_ROOT', '')
if _helm_root:
    sys.path.insert(0, _helm_root)
import torch
import bench_helm_d_unified as B
from kernels.tangentres_triton_helm import TritonTangentResidualHelm


def rel(a, b):
    return ((a - b).norm() / b.norm().clamp_min(1e-30)).item()


def main():
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    dev = 'cuda'
    ctx = 2049
    torch.manual_seed(0)
    flags, _ = B.CONFIGS['TangentResidual']
    m = B.build(flags, ctx, torch.float32, dev)
    opt = B.make_optimizer(m)
    tok = torch.randint(0, B.VOCAB, (4, ctx), device=dev)

    blk = m.resblocks[-1]
    ref = blk.res2
    tri = TritonTangentResidualHelm(ref.manifold).to(dev)
    caught = {}

    def hook(mod, args, kwargs):
        caught['args'] = tuple(a.detach().clone() if torch.is_tensor(a) else a
                               for a in args)
        caught['kwargs'] = dict(kwargs)
    h = ref.register_forward_pre_hook(hook, with_kwargs=True)

    print(f'{"step":>5} {"loss":>10} {"max|t|":>11} {"fwd rel":>10} '
          f'{"gx rel":>10} {"gy rel":>10}')
    worst = (0.0, -1)
    for i in range(steps):
        loss = B.train_step(m, opt, tok).item()
        a = caught['args']
        if len(a) < 2:
            continue
        x, y = a[0], a[1]
        mx = max(x[..., 0].abs().max().item(), y[..., 0].abs().max().item())
        xa = x.clone().requires_grad_(True); ya = y.clone().requires_grad_(True)
        xb = x.clone().requires_grad_(True); yb = y.clone().requires_grad_(True)
        with torch.enable_grad():
            oa = ref(xa, ya)
            ob = tri(xb, yb)
            g = torch.randn_like(oa)
            oa.backward(g); ob.backward(g.clone())
        f = rel(ob, oa); gx = rel(xb.grad, xa.grad); gy = rel(yb.grad, ya.grad)
        if max(f, gx, gy) > worst[0] and math.isfinite(max(f, gx, gy)):
            worst = (max(f, gx, gy), i)
        if i < 12 or i % 25 == 0 or max(f, gx, gy) > 1e-3 or not math.isfinite(f + gx + gy):
            print(f'{i:5d} {loss:10.4g} {mx:11.4g} {f:10.3e} {gx:10.3e} {gy:10.3e}')
        if not math.isfinite(f + gx + gy):
            print(f'  ^^ non-finite kernel result at max|t|={mx:.4g}')
            break
    h.remove()
    print(f'\nworst finite rel err {worst[0]:.3e} at step {worst[1]}')


if __name__ == '__main__':
    main()

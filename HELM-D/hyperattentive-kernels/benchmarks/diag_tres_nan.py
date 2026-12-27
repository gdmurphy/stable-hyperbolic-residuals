"""Find where the Triton TangentResidual diverges during training.

Part 6 showed the PyTorch reference reaching warm loss 0.0009 over 300 steps
while the Triton model goes NaN. Single-step correctness passed (param delta
4.9e-05, inside the fp32-vs-fp64 floor), so the failure is something that only
appears once training walks the weights somewhere.

Runs both arms from the identical seed, logs per-step loss, and on the first
non-finite step reports the state of the deepest residual site's inputs in BOTH
models: the time component (which drives acosh) and the spatial norm. The
hypothesis to kill or confirm: HELM's Acosh computes x*x explicitly, which
overflows fp32 at x > ~1.8e19, whereas libdevice.acosh (used before the
exact-floor rewrite) never forms x*x. If so the kernel inherits an overflow the
reference reaches more slowly, or not at all.
"""
import os, sys, math
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
_helm_root = os.environ.get('HELM_ROOT', '')
if _helm_root:
    sys.path.insert(0, _helm_root)
import torch
import bench_helm_d_unified as B


def probe(m):
    """Max |time component| and max spatial norm seen at the deepest site."""
    st = {}
    blk = m.resblocks[-1]

    def hook(mod, args, kwargs):
        vals = [a for a in args if torch.is_tensor(a) and a.is_floating_point()]
        for i, a in enumerate(vals):
            t = a[..., 0].abs().max().item()
            s = a[..., 1:].norm(dim=-1).max().item()
            st[f'arg{i}_t'] = max(st.get(f'arg{i}_t', 0.0), t)
            st[f'arg{i}_sp'] = max(st.get(f'arg{i}_sp', 0.0), s)
        return None
    h = blk.res2.register_forward_pre_hook(hook, with_kwargs=True)
    return h, st


def run(use_triton, steps, ctx, dev):
    torch.manual_seed(0)
    flags, _ = B.CONFIGS['TangentResidual']
    m = B.build(flags, ctx, torch.float32, dev)
    n_sw = B.swap_to_triton(m) if use_triton else 0
    opt = B.make_optimizer(m)
    tok = torch.randint(0, B.VOCAB, (4, ctx), device=dev)
    h, st = probe(m)
    hist = []
    first_bad = None
    for i in range(steps):
        st.clear()
        loss = B.train_step(m, opt, tok).item()
        hist.append(loss)
        if not math.isfinite(loss) and first_bad is None:
            first_bad = (i, dict(st))
            break
    h.remove()
    tag = 'Triton' if use_triton else 'PyTorch'
    print(f'== {tag} (sites swapped={n_sw})')
    idx = [0, 1, 2, 5, 10, 20, 50, 100, 150, 200, 250, 299]
    print('   loss:', ', '.join(f'{i}:{hist[i]:.4g}' for i in idx if i < len(hist)))
    if first_bad:
        i, s = first_bad
        print(f'   FIRST NON-FINITE at step {i}')
        print(f'   deepest-site inputs that step: ' +
              ', '.join(f'{k}={v:.4g}' for k, v in sorted(s.items())))
        # fp32 overflows at 3.4e38, and HELM's Acosh forms x*x
        for k, v in sorted(s.items()):
            if k.endswith('_t') and v > 1.8e19:
                print(f'   *** {k}={v:.4g} exceeds sqrt(fp32 max) ~1.8e19: '
                      f'x*x in Acosh overflows to inf ***')
    else:
        print(f'   all {len(hist)} steps finite, final={hist[-1]:.6g}')
        print('   max site magnitudes last step: ' +
              ', '.join(f'{k}={v:.4g}' for k, v in sorted(st.items())))
    del m, opt
    torch.cuda.empty_cache()
    return hist, first_bad


if __name__ == '__main__':
    steps = int(sys.argv[1]) if len(sys.argv) > 1 else 300
    dev = 'cuda'
    ctx = 2049
    print(f'TangentResidual divergence diagnostic, {steps} steps, fp32\n')
    run(False, steps, ctx, dev)
    print()
    run(True, steps, ctx, dev)

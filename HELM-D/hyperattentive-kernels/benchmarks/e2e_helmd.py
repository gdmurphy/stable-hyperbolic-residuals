"""Part 3: end-to-end HELM-D 2x forward, PyTorch LAttnRes vs Triton LAttnRes.

Builds LTransformerDecoder(arch='L6_W780_A12', residual_mode='lattnres') and feeds random
token ids -- no dataset or tokenizer needed. Then swaps every block's res1/res2 for the
Triton version and re-measures.

KEY INTEGRATION DETAIL: helm_d._apply_residual dispatches on
`isinstance(res_module, LAttnRes)`. A bare TritonLAttnRes would NOT match and would fall
through to `res_module(x, y)` -- the wrong signature, silently. So the shim below
SUBCLASSES LAttnRes purely so the isinstance check passes. Nothing in helm_d or the
kernel module is modified.
"""
import argparse, json, os, sys
import torch

sys.path.insert(0, os.environ.get('HELM_PATH', '../helm'))
sys.path.insert(0, '.')
from helm.modules.helm_d import LTransformerDecoder
from helm.hypercore.nn.conv.conv_util_layers import LAttnRes
from helm.hypercore.manifolds.lorentzian import Lorentz
from lattnres_triton import lattnres_forward_triton


class TritonLAttnResShim(LAttnRes):
    """Triton forward, but isinstance(_, LAttnRes) is True so dispatch works."""
    def forward(self, all_outputs, end_idx):
        active = all_outputs[..., :end_idx, :]
        c = self.c.item() if torch.is_tensor(self.c) else float(self.c)
        tau = self.tau.item() if torch.is_tensor(getattr(self, 'tau', 1.0)) else 1.0
        x = lattnres_forward_triton(active, self.weight_proj.weight,
                                    self.weight_proj.bias, tau=tau, c=c,
                                    eps=self.eps)
        # HELM-D applies spatial scaling (4.0*sqrt(d_model) ~= 111.7 at W780) and an
        # optional manifold_out rescale AFTER the centroid. The kernel does not fuse
        # these; omitting them caused a 19% end-to-end error.
        if getattr(self, 'use_scale', False) and self.scale is not None:
            sc = self.scale
            x_space = (sc.exp() if getattr(self, 'learned_scale', False) else sc) * x[..., 1:]
            x_time = ((x_space ** 2).sum(dim=-1, keepdims=True) + c).clamp_min(self.eps).sqrt()
            x = torch.cat([x_time, x_space], dim=-1)
        if getattr(self, 'manifold_out', None) is not None:
            x = x * (self.manifold_out.c / c).sqrt()
        return x


def swap_to_triton(model):
    """Replace every LAttnRes residual module with the Triton shim, weights copied."""
    n = 0
    for blk in model.resblocks:
        for attr in ('res1', 'res2'):
            mod = getattr(blk, attr, None)
            if isinstance(mod, LAttnRes) and not isinstance(mod, TritonLAttnResShim):
                shim = TritonLAttnResShim(mod.manifold, mod.weight_proj.in_features - 1,
                                          num_heads=mod.num_heads)
                shim.load_state_dict(mod.state_dict())
                shim = shim.to(next(mod.parameters()).device).to(
                    next(mod.parameters()).dtype)
                for extra in ('eps', 'use_scale', 'scale', 'learned_scale',
                              'manifold_out', 'num_heads', 'c', '_tau', 'log_tau',
                              'learnable_tau', 'layer_scale_route'):
                    if hasattr(mod, extra):
                        setattr(shim, extra, getattr(mod, extra))
                setattr(blk, attr, shim)
                n += 1
    return n


def bench(fn, warmup=20, iters=100):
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
    ap.add_argument('--arch', default='L6_W780_A12')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--vocab', type=int, default=50432)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--dtype', default='bf16')
    ap.add_argument('--out', default='raw/e2e_helmd.json')
    a = ap.parse_args()

    dev = 'cuda'
    dt = torch.bfloat16 if a.dtype == 'bf16' else torch.float32
    print(f'GPU={torch.cuda.get_device_name(0)} arch={a.arch} B={a.batch} S={a.seq} '
          f'dtype={a.dtype}')

    mi, mh, mo = Lorentz(c=1.0), Lorentz(c=1.0), Lorentz(c=1.0)
    torch.manual_seed(0)
    model = LTransformerDecoder(mi, mh, mo, arch=a.arch, vocab_size=a.vocab,
                                context_length=a.seq, residual_mode='lattnres').to(dev).to(dt)
    model.eval()
    toks = torch.randint(0, a.vocab, (a.batch, a.seq), device=dev)

    with torch.inference_mode():
        out_pt = model(toks).float()
        m_pt, s_pt = bench(lambda: model(toks), iters=a.iters)
    print(f'PyTorch LAttnRes  full forward: {m_pt:.3f} +/- {s_pt:.3f} ms')

    n = swap_to_triton(model)
    print(f'swapped {n} residual modules to Triton')
    with torch.inference_mode():
        out_tri = model(toks).float()
        m_tri, s_tri = bench(lambda: model(toks), iters=a.iters)
    print(f'Triton  LAttnRes  full forward: {m_tri:.3f} +/- {s_tri:.3f} ms')

    rel = ((out_tri - out_pt).norm() / out_pt.norm().clamp_min(1e-12)).item()
    fin = bool(torch.isfinite(out_tri).all())
    gate = 5e-3 if a.dtype == 'bf16' else 1e-3
    print(f'\nfull-forward output rel_norm={rel:.3e} finite={fin} '
          f'-> {"PASS" if (fin and rel < gate) else "FAIL"} (gate {gate:.0e})')
    print(f'END-TO-END speedup: {m_pt/m_tri:.3f}x  ({m_pt - m_tri:+.3f} ms of {m_pt:.3f})')
    print(f'residual-op speedup was 2.83x; fraction realised end-to-end: '
          f'{100*(m_pt-m_tri)/m_pt:.1f}% of total forward time saved')

    json.dump(dict(arch=a.arch, batch=a.batch, seq=a.seq, dtype=a.dtype,
                   pytorch_ms=m_pt, triton_ms=m_tri, speedup=m_pt/m_tri,
                   rel_norm=rel, finite=fin, n_swapped=n,
                   pct_time_saved=100*(m_pt-m_tri)/m_pt),
              open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

"""Unified runtime benchmark on HELM-D 2x, using the reference residual implementations.

Everything is built from the reference `attn-res` branch verbatim: the model class
(`LTransformerDecoder`, arch `L6_W780_A12`), every residual (including his
`NaiveResidual` = space-like addition and `ParallelTransport` = Mobius /
parallel-transport addition), and the reference optimizer split (AdamW on
Euclidean params, Riemannian Adam on ManifoldParameters, grad clip 1.0).

Kernels are swapped in AFTER construction by replacing `block.res1/res2` with
Triton wrappers that copy the reference module's parameters (`load_from`). This
is equivalent to a `kernel_backend="triton"` flag but leaves the reference
implementation unmodified.

Parts (select with --part):
  correct   one full training step, PyTorch vs Triton, parameter deltas compared
            against the model's own fp32-vs-fp64 noise floor
  op        each residual in isolation, fwd+bwd, on tensors captured from the
            deepest site of the real model; 100 warmup + 500 timed
  e2e       full training step per residual config, warmed 300 optimizer steps,
            100 warmup + 500 timed

Precision: fp32 throughout, for comparability with every earlier kernel
measurement. NOTE the reference training runs use `--mixed_precision bf16`; bf16 step
times are not measured here.

Data: random token ids. Step time is shape-determined; no dataset is needed.
"""
import argparse, copy, json, os, sys, time
import torch

HELM_ROOT = os.environ.get('HELM_ROOT', '')
SHIMS = os.environ.get('HELM_SHIMS',
                       os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '_shims'))
for p in (HELM_ROOT, SHIMS):
    if not p:
        continue
    if p not in sys.path:
        sys.path.insert(0, p)
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geoopt import ManifoldParameter
from helm.hypercore.manifolds import Lorentz
from helm.hypercore.optimizers import Optimizer
from helm.modules.helm_d import LTransformerDecoder
import helm.hypercore.nn as hnn

from kernels.tangentres_triton_helm import TritonTangentResidualHelm
from kernels.tangentattnres_triton_helm import TritonTangentAttnResHelm
from kernels.lattnres_helm_wrapper import TritonLAttnResHelm

ARCH = 'L6_W780_A12'
VOCAB = 128256
LR, WD, CLIP = 4e-4, 0.01, 1.0

# label -> (the reference model flags, whether our Triton kernel is swapped in)
CONFIGS = {
    'LResNet':          (dict(), False),
    'NaiveResidual':    (dict(naive_res=True), False),           # space-like
    'ParallelTransport': (dict(pt_res=True), False),             # Mobius / PT
    'TangentResidual':  (dict(tangent_res=True), True),
    'LAttnRes':         (dict(attnres=True), True),
    'TangentAttnRes':   (dict(tangent_attnres=True), True),
}


def build(flags, ctx, dtype, dev):
    m = Lorentz(1.0)
    model = LTransformerDecoder(m, Lorentz(1.0), Lorentz(1.0), ARCH, VOCAB, ctx, **flags)
    return model.to(dev).to(dtype)


def swap_to_triton(model):
    """Replace each block's res1/res2 with the matching Triton wrapper."""
    n = 0
    for blk in model.resblocks:
        for site in ('res1', 'res2'):
            ref = getattr(blk, site)
            w = next((p for p in ref.parameters()), None)
            dev = w.device if w is not None else next(model.parameters()).device
            dt = w.dtype if w is not None else next(model.parameters()).dtype
            if isinstance(ref, hnn.TangentAttnRes):
                new = TritonTangentAttnResHelm(ref.manifold, ref.weight.in_features - 1)
            elif isinstance(ref, hnn.LAttnRes):
                new = TritonLAttnResHelm(ref.manifold, ref.weight.in_features - 1)
            elif isinstance(ref, hnn.TangentResidual):
                new = TritonTangentResidualHelm(ref.manifold)
            else:
                continue
            new = new.to(dev).to(dt).load_from(ref)
            setattr(blk, site, new)
            n += 1
    return n


def make_optimizer(model):
    """the reference split: AdamW (Euclidean) + Riemannian Adam (ManifoldParameters)."""
    no_decay, base = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad or isinstance(p, ManifoldParameter):
            continue
        is_nd = (name.endswith('.bias') or (name.endswith('.weight') and 'norm' in name.lower())
                 or name.endswith('.scale') or 'w_x' in name.lower())
        (no_decay if is_nd else base).append(p)
    opt_euc = torch.optim.AdamW([{'params': base, 'lr': LR, 'weight_decay': WD},
                                 {'params': no_decay, 'lr': LR, 'weight_decay': 0.0}])
    opt = Optimizer(model, euc_optimizer_type='adamW', euc_lr=LR, euc_weight_decay=WD,
                    hyp_optimizer_type='radam', hyp_lr=LR, hyp_weight_decay=0.0,
                    stabilize=1)
    opt.optimizer[0] = opt_euc
    return opt


def train_step(model, opt, tokens):
    for o in opt.optimizer:
        o.zero_grad(set_to_none=True)
    logits = model(tokens[:, :-1])
    loss = torch.nn.functional.cross_entropy(
        logits.reshape(-1, logits.shape[-1]).float(), tokens[:, 1:].reshape(-1))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), CLIP)
    for o in opt.optimizer:
        o.step()
    return loss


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
    # The mean is reported for continuity, but the MEDIAN is what the results
    # quote: these nodes are shared, and a handful of multi-ms stalls can move
    # the mean by more than the effect being measured (one devel run showed
    # LAttnRes-Triton at 1.44 +/- 4.68 ms -- a std 3x the mean, i.e. outliers,
    # not kernel variance). p95/max make any such stall visible instead of
    # silently averaged in.
    q = torch.tensor([0.05, 0.5, 0.95], dtype=t.dtype)
    p05, med, p95 = torch.quantile(t, q).tolist()
    return dict(ms=t.mean().item(), std=t.std().item(), median=med,
                p05=p05, p95=p95, min=t.min().item(), max=t.max().item(),
                iters=len(ts))


def global_rel(da, db):
    num = den = 0.0
    for k in da:
        num += (da[k] - db[k]).double().pow(2).sum().item()
        den += db[k].double().pow(2).sum().item()
    return (num ** 0.5) / max(den ** 0.5, 1e-300)


# ---------------------------------------------------------------- correct
def part_correct(a, dev, res):
    print('== Part 3c: full training step, PyTorch vs Triton ==')
    ctx = a.correct_seq + 1
    out = {}
    for label, (flags, kernel) in CONFIGS.items():
        if not kernel:
            continue
        torch.manual_seed(0)
        tok = torch.randint(0, VOCAB, (a.correct_batch, ctx), device=dev)

        def one_step(dtype, triton):
            torch.manual_seed(0)
            m = build(flags, ctx, dtype, dev)
            if triton:
                swap_to_triton(m)
            before = {k: v.detach().clone() for k, v in m.named_parameters()}
            opt = make_optimizer(m)
            loss = train_step(m, opt, tok)
            delta = {k: (v.detach() - before[k]) for k, v in m.named_parameters()}
            return loss.item(), delta

        l_py, d_py = one_step(torch.float32, False)
        l_tr, d_tr = one_step(torch.float32, True)
        l_64, d_64 = one_step(torch.float64, False)
        kernel_err = global_rel(d_tr, d_py)
        floor = global_rel(d_py, d_64)
        ok = kernel_err <= max(1e-5, 10.0 * floor)
        out[label] = dict(loss_pytorch=l_py, loss_triton=l_tr, delta_rel=kernel_err,
                          floor_fp32_vs_fp64=floor, pass_=ok)
        print(f'  {label:16s} loss py={l_py:.6f} tri={l_tr:.6f}  param-delta rel={kernel_err:.3e}  '
              f'floor={floor:.3e}  {"PASS" if ok else "FAIL"}')
    res['correct'] = out


# ---------------------------------------------------------------- op
def part_op(a, dev, res):
    print(f'== Part 5: op-level fwd+bwd, deepest site, batch {a.batch} x seq {a.seq}, fp32 ==')
    ctx = a.seq
    rows = {}
    for label, (flags, kernel) in CONFIGS.items():
        torch.manual_seed(0)
        m = build(flags, ctx, torch.float32, dev)
        blk = m.resblocks[-1]
        caught = {}

        def hook(mod, args, kwargs):
            caught['args'] = tuple(x.detach().clone() if torch.is_tensor(x) else x for x in args)
            caught['kwargs'] = {k: v for k, v in kwargs.items()}
        h = blk.res2.register_forward_pre_hook(hook, with_kwargs=True)
        tok = torch.randint(0, VOCAB, (a.batch, ctx), device=dev)
        with torch.no_grad():
            m(tok)
        h.remove()
        ref = blk.res2

        finite = all(torch.isfinite(x).all().item() for x in caught['args']
                     if torch.is_tensor(x) and x.is_floating_point())
        source = 'captured'
        if not finite:
            # e.g. ParallelTransport: the residual stream grows ~1000x per block
            # at init and overflows fp32 by layer 4, so the deepest-site inputs
            # are inf/NaN. Timing NaNs would be meaningless, so substitute
            # finite inputs of the identical shape and record that we did.
            source = 'synthetic (captured inputs non-finite)'
            gen = torch.Generator(device=dev).manual_seed(0)
            new_args = []
            for x in caught['args']:
                if torch.is_tensor(x) and x.is_floating_point():
                    sp = torch.randn(*x.shape[:-1], x.shape[-1] - 1, device=dev,
                                     generator=gen, dtype=x.dtype)
                    t = (sp.pow(2).sum(-1, keepdim=True) + 1.0).sqrt()
                    new_args.append(torch.cat([t, sp], -1))
                else:
                    new_args.append(x)
            caught['args'] = tuple(new_args)

        def step_with(mod):
            args = tuple(x.clone().requires_grad_(True) if torch.is_tensor(x) and x.is_floating_point()
                         else x for x in caught['args'])
            o = mod(*args, **caught['kwargs'])
            o.float().pow(2).sum().backward()

        shp = tuple(caught['args'][0].shape)
        st = bench(lambda: step_with(ref), a.warmup_op, a.iters_op)
        mean, std, med = st['ms'], st['std'], st['median']
        rows[f'{label} (PyTorch)' if kernel else label] = dict(**st, shape=shp,
                                                               input_source=source)
        print(f'  {(label + " (PyTorch)") if kernel else label:28s} {mean:9.4f} +/- {std:.4f} ms  med={med:.4f}  '
              f'shape={shp}  inputs={source}')
        if kernel:
            swap_to_triton(m)
            tri = m.resblocks[-1].res2
            st = bench(lambda: step_with(tri), a.warmup_op, a.iters_op)
            mean, std, med = st['ms'], st['std'], st['median']
            rows[f'{label} (Triton)'] = dict(**st, shape=shp,
                                             input_source=source)
            print(f'  {label + " (Triton)":28s} {mean:9.4f} +/- {std:.4f} ms  med={med:.4f}')
        del m
        torch.cuda.empty_cache()
    base = rows['LResNet']['ms']
    for r in rows.values():
        r['vs_lresnet'] = r['ms'] / base
        r['std_pct'] = 100 * r['std'] / r['ms']
    res['op'] = rows


# ---------------------------------------------------------------- e2e
def part_e2e(a, dev, res):
    print(f'== Part 6: full training step, batch {a.batch} x seq {a.seq}, fp32, '
          f'warm {a.warm} steps ==')
    ctx = a.seq + 1
    rows = {}
    for label, (flags, kernel) in CONFIGS.items():
      # A config with a kernel is run BOTH ways. Without the PyTorch arm there
      # is no end-to-end speedup to quote -- only cross-config ratios against
      # LResNet -- and no way to tell whether a divergent warm loss comes from
      # the kernel or from the reference maths.
      for use_tri in ((False, True) if kernel else (False,)):
        torch.manual_seed(0)
        m = build(flags, ctx, torch.float32, dev)
        n_sw = swap_to_triton(m) if use_tri else 0
        opt = make_optimizer(m)
        tok = torch.randint(0, VOCAB, (a.batch, ctx), device=dev)
        warm_loss = float('nan')
        for _ in range(a.warm):
            warm_loss = train_step(m, opt, tok).item()
        st = bench(lambda: train_step(m, opt, tok), a.warmup, a.iters)
        mean, std, med = st['ms'], st['std'], st['median']
        name = (f'{label} (Triton)' if use_tri else
                (f'{label} (PyTorch)' if kernel else label))
        rows[name] = dict(**st, sites_swapped=n_sw,
                          warm_loss=warm_loss, warm_loss_finite=bool(warm_loss == warm_loss
                                                                     and abs(warm_loss) != float('inf')),
                          peak_mem_gb=torch.cuda.max_memory_allocated() / 1e9)
        print(f'  {name:26s} {mean:9.2f} +/- {std:.2f} ms  med={med:.2f}   sites swapped={n_sw}  '
              f'warm loss={warm_loss:.4f}')
        del m, opt
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
    base, base_med = rows['LResNet']['ms'], rows['LResNet']['median']
    for name, r in rows.items():
        r['vs_lresnet'] = r['ms'] / base
        r['vs_lresnet_median'] = r['median'] / base_med
        r['std_pct'] = 100 * r['std'] / r['ms']
        if name.endswith('(Triton)'):
            py = rows.get(name.replace('(Triton)', '(PyTorch)'))
            if py:
                r['speedup_vs_pytorch'] = py['ms'] / r['ms']
                r['speedup_vs_pytorch_median'] = py['median'] / r['median']
    res['e2e'] = rows


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--part', choices=['correct', 'op', 'e2e', 'all'], default='all')
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--seq', type=int, default=2048)
    ap.add_argument('--correct-batch', type=int, default=1)
    ap.add_argument('--correct-seq', type=int, default=256)
    ap.add_argument('--warmup-op', type=int, default=100)
    ap.add_argument('--iters-op', type=int, default=500)
    ap.add_argument('--warm', type=int, default=300)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--out', default='raw/helm_d_unified.json')
    a = ap.parse_args()
    dev = 'cuda'
    res = dict(gpu=torch.cuda.get_device_name(0), torch=torch.__version__, arch=ARCH,
               vocab=VOCAB, dtype='fp32', batch=a.batch, seq=a.seq)
    print(f'GPU={res["gpu"]}  arch={ARCH}  vocab={VOCAB}\n')
    if a.part in ('correct', 'all'):
        part_correct(a, dev, res)
    if a.part in ('op', 'all'):
        part_op(a, dev, res)
    if a.part in ('e2e', 'all'):
        part_e2e(a, dev, res)
    json.dump(res, open(a.out, 'w'), indent=1, default=str)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()

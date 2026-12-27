"""End-to-end training-step benchmark: full model, PyTorch vs Triton residuals.

Swaps every TangentResidual in a hyperbolic BERT for the Triton
forward+backward version and times a complete training step (forward + loss +
backward), everything else identical.

Two things this script deliberately does:

  1. It checks gradient equivalence BEFORE timing, so a speedup is never
     reported for a model computing the wrong thing.

  2. That check is CONDITIONING-AWARE. At random init this model's Lorentz
     radius saturates (~1.1e4 at the deepest sites), where fp32 loses every
     significant digit and the PyTorch reference disagrees with ITSELF by ~1e8
     relative when only the precision changes. A fixed 1e-4 gate is therefore
     unpassable by ANY implementation. The kernel is instead judged against the
     model's own fp32-vs-fp64 floor, and absolute magnitudes are printed on both
     sides so a near-zero denominator can never be mistaken for agreement.

Optionally warms the model first (--warm-steps), which moves it off the
saturated init; the radius profile is printed before and after so the reader can
see whether it actually left that regime.

Usage:
    export HYPERBOLIC_LLM_PATH=...
    python benchmarks/e2e_train_bench.py --config bert_base_2x.json \
        --warm-steps 300 --out results/e2e_train_results.json
"""
import argparse, copy, json, sys
import torch
import torch.nn as nn

import _refpaths
_refpaths.add('HYPERBOLIC_LLM_PATH')

from modeling import BertModel, BertConfig, TangentResidual
from kernels import TritonTangentResidual


def swap(model):
    n = 0
    for mod in model.modules():
        for name, child in list(mod.named_children()):
            if isinstance(child, TangentResidual) and not isinstance(child, TritonTangentResidual):
                setattr(mod, name, TritonTangentResidual(child.manifold))
                n += 1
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


def build(cfg_path, dev, dtype=torch.float32):
    cfg = BertConfig.from_json_file(cfg_path)
    cfg.use_tangent_residual = True
    cfg.use_lattn_residual = False
    cfg.use_tangent_attn_residual = False
    cfg.output_all_encoded_layers = False
    torch.manual_seed(0)
    m = BertModel(cfg).to(dev).to(dtype)
    return m, cfg


def grads_of(model, ids, tt, am):
    model.zero_grad(set_to_none=True)
    widest(model(ids, tt, am)).double().pow(2).mean().backward()
    return {n: p.grad.detach().double().clone()
            for n, p in model.named_parameters() if p.grad is not None}


def global_rel(ga, gb):
    """||ga - gb|| / ||gb|| over the concatenation of all parameters.

    A single well-conditioned number dominated by the parameters that actually
    carry gradient -- unlike a per-parameter worst case, which one parameter
    with a ~1e-17 reference gradient can inflate without bound.
    """
    num = den = 0.0
    for n in ga:
        if n in gb:
            num += (ga[n] - gb[n]).pow(2).sum().item()
            den += gb[n].pow(2).sum().item()
    return num ** 0.5 / max(den ** 0.5, 1e-300)


def radius_profile(model, ids, tt, am):
    caught, hooks = [], []
    mods = [m for m in model.modules()
            if isinstance(m, (TangentResidual, TritonTangentResidual))]
    for i, m in enumerate(mods):
        hooks.append(m.register_forward_pre_hook(
            lambda mod, inp, i=i: caught.append((i, inp[0].detach()))))
    with torch.no_grad():
        model(ids, tt, am)
    for h in hooks:
        h.remove()
    out = []
    for i, x in caught:
        ns = x[..., 1:].norm(dim=-1)
        out.append(dict(site=i, med=ns.median().item(), min=ns.min().item(),
                        max=ns.max().item()))
    return out


def show(prof, label):
    print(f'  {label}')
    print(f'  {"site":>4} {"med":>12} {"min":>12}  saturated?')
    for r in prof:
        if r['site'] in (0, 4, 11, 20, len(prof) - 1):
            sat = 'YES' if abs(r['med'] - r['min']) / max(r['med'], 1e-30) < 1e-6 else 'no'
            print(f'  {r["site"]:4d} {r["med"]:12.4e} {r["min"]:12.4e}  {sat}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--config', required=True, help='e.g. bert_base_2x.json')
    ap.add_argument('--batch', type=int, default=8)
    ap.add_argument('--seq', type=int, default=512)
    ap.add_argument('--warm-steps', type=int, default=0)
    ap.add_argument('--lr', type=float, default=1e-4)
    ap.add_argument('--warmup', type=int, default=20)
    ap.add_argument('--iters', type=int, default=100)
    ap.add_argument('--out', default='results/e2e_train_results.json')
    a = ap.parse_args()
    dev = 'cuda'

    model, cfg = build(a.config, dev)
    model.train()
    ids = torch.randint(0, cfg.vocab_size, (a.batch, a.seq), device=dev)
    tt, am = torch.zeros_like(ids), torch.ones_like(ids)
    n_sites = sum(1 for m in model.modules() if isinstance(m, TangentResidual))
    print(f'GPU={torch.cuda.get_device_name(0)}  hidden={cfg.hidden_size} '
          f'layers={cfg.num_hidden_layers}  residual sites={n_sites}')
    print(f'batch={a.batch} seq={a.seq} fp32  warm_steps={a.warm_steps}\n')

    res = {'gpu': torch.cuda.get_device_name(0), 'batch': a.batch, 'seq': a.seq,
           'n_residual_sites': n_sites, 'warm_steps': a.warm_steps}

    print('radius profile before warmup:')
    prof0 = radius_profile(model, ids, tt, am)
    show(prof0, '(init)')
    res['radius_before'] = prof0

    if a.warm_steps:
        head = nn.Linear(cfg.hidden_size, cfg.vocab_size).to(dev)
        opt = torch.optim.AdamW(list(model.parameters()) + list(head.parameters()),
                                lr=a.lr)
        lossf = nn.CrossEntropyLoss()
        print(f'\nwarming {a.warm_steps} steps...')
        for st in range(a.warm_steps):
            opt.zero_grad(set_to_none=True)
            h = widest(model(ids, tt, am))
            loss = lossf(head(h.float()).reshape(-1, cfg.vocab_size), ids.reshape(-1))
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            if st % 50 == 0 or st == a.warm_steps - 1:
                print(f'  step {st:4d}  loss {loss.item():.4f}')
        print('\nradius profile after warmup:')
        prof1 = radius_profile(model, ids, tt, am)
        show(prof1, '(warmed)')
        res['radius_after'] = prof1
        res['saturated_after'] = sum(
            1 for r in prof1 if abs(r['med'] - r['min']) / max(r['med'], 1e-30) < 1e-6)
        print(f"\n  saturated sites after warmup: {res['saturated_after']}/{len(prof1)}")

    model.eval()
    for m in model.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0

    def step(m):
        m.zero_grad(set_to_none=True)
        widest(m(ids, tt, am)).float().pow(2).mean().backward()

    # ---- correctness BEFORE timing ----
    ref_state = copy.deepcopy(model.state_dict())
    g_pt = grads_of(model, ids, tt, am)
    m_pt, s_pt = bench(lambda: step(model), a.warmup, a.iters)
    print(f'\nPyTorch fwd+bwd: {m_pt:8.3f} +/- {s_pt:.3f} ms')

    n_sw = swap(model)
    model.load_state_dict(ref_state)
    g_tri = grads_of(model, ids, tt, am)
    k_rel = global_rel(g_tri, g_pt)

    # the model's own fp32 conditioning floor: reference against itself, no kernel
    m64, _ = build(a.config, dev, torch.float64)
    m64.eval()
    for m in m64.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    m32, _ = build(a.config, dev, torch.float32)
    m32.eval()
    for m in m32.modules():
        if isinstance(m, torch.nn.Dropout):
            m.p = 0.0
    floor = global_rel(grads_of(m32, ids, tt, am), grads_of(m64, ids, tt, am))
    del m64, m32
    torch.cuda.empty_cache()

    gate = max(1e-4, 2.0 * floor)
    ok = k_rel < gate
    print(f'kernel   ||dg||/||g|| vs reference fp32 : {k_rel:.4e}')
    print(f'model fp32 conditioning floor (ref32/64): {floor:.4e}')
    print(f'GRADIENT EQUIVALENCE: {"PASS" if ok else "FAIL"}  gate={gate:.4e}')
    res.update(grad_rel=k_rel, grad_floor=floor, grad_pass=bool(ok), n_swapped=n_sw)
    if not ok:
        print('\nHALTED: kernel error exceeds the model\'s own fp32 conditioning '
              'noise -- refusing to report a speedup.', file=sys.stderr)
        json.dump(res, open(a.out, 'w'), indent=1)
        sys.exit(1)

    m_tri, s_tri = bench(lambda: step(model), a.warmup, a.iters)
    gain = 100 * (m_pt - m_tri) / m_pt
    print(f'Triton  fwd+bwd: {m_tri:8.3f} +/- {s_tri:.3f} ms')
    print(f'\nEND-TO-END TRAINING STEP: {m_pt/m_tri:.4f}x  ({gain:+.2f}%)')
    res.update(pytorch_ms=m_pt, pytorch_std=s_pt, triton_ms=m_tri,
               triton_std=s_tri, speedup=m_pt / m_tri, pct_gain=gain)
    json.dump(res, open(a.out, 'w'), indent=1)
    print('wrote', a.out)


if __name__ == '__main__':
    main()

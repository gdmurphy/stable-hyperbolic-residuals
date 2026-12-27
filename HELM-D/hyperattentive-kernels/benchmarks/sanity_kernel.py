"""Pressure-test the LAttnRes Triton kernel before it goes in the paper.

Covers Parts 1 (correctness sweep + edge cases), 2 (speedup stability), 5 (gradient
safety). Read-only: does not modify the kernel or HELM-D source.

Gates (from the brief):
  fp32 rel_norm < 1e-6   |   bf16 rel_norm < 5e-3   |   speedup std < 3% of mean
"""
import argparse, itertools, json, os, sys, traceback
import torch
import torch.nn as nn

sys.path.insert(0, os.environ.get('HELM_PATH', '../helm'))
sys.path.insert(0, '.')
from helm.hypercore.nn.conv.conv_util_layers import LAttnRes, LResNet
from helm.hypercore.manifolds.lorentzian import Lorentz
from lattnres_triton import TritonLAttnRes

FP32_GATE, BF16_GATE, STD_GATE = 1e-6, 5e-3, 0.03


def make_stack(B, S, K, D, dev, dtype, mode='normal', seed=0):
    """Build a stack of valid Lorentz points, with pathological variants."""
    torch.manual_seed(seed)
    if mode == 'zeros':                      # every point at the origin
        sp = torch.zeros(B, S, K, D, device=dev)
    elif mode == 'tiny_space':               # space components ~0 (v1's failure zone)
        sp = torch.randn(B, S, K, D, device=dev) * 1e-6
    elif mode == 'large':                    # near bf16 range limit
        sp = torch.randn(B, S, K, D, device=dev) * 100.0
    else:
        sp = torch.randn(B, S, K, D, device=dev) * 0.1
    t = (sp.pow(2).sum(-1, keepdim=True) + 1.0).sqrt()
    return torch.cat([t, sp], dim=-1).to(dtype)


def compare(ref, tri, st, K):
    with torch.inference_mode():
        a, b = ref(st, K).float(), tri(st, K).float()
    rel = ((b - a).norm() / a.norm().clamp_min(1e-12)).item()
    return rel, bool(torch.isfinite(b).all()), bool(torch.isnan(b).any())


def bench(fn, warmup=100, iters=500):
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


def build_pair(man, D, dev, dtype):
    ref = LAttnRes(man, D, num_heads=1).to(dev).to(dtype)
    tri = TritonLAttnRes(man, D).to(dev).to(dtype).load_from(ref)
    return ref, tri


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--iters', type=int, default=500)
    ap.add_argument('--warmup', type=int, default=100)
    ap.add_argument('--quick', action='store_true')
    ap.add_argument('--out', default='raw/sanity.json')
    a = ap.parse_args()
    dev = 'cuda'
    gpu = torch.cuda.get_device_name(0)
    import triton
    print(f'GPU={gpu} torch={torch.__version__} triton={triton.__version__}\n')
    man = Lorentz(c=1.0)
    results = {'gpu': gpu, 'torch': torch.__version__, 'triton': triton.__version__}

    # ============ PART 5 first: gradient safety (most dangerous if wrong) ============
    print('=== PART 5: gradient safety ===')
    grad = {}
    D, K = 128, 5
    st = make_stack(2, 8, K, D, dev, torch.float32).requires_grad_(True)
    ref, tri = build_pair(man, D, dev, torch.float32)
    try:
        out = tri(st, K)
        grad['raises_on_requires_grad'] = False
        grad['note'] = 'forward returned WITHOUT raising'
        try:
            out.sum().backward()
            leaked = st.grad is not None and torch.isfinite(st.grad).all()
            grad['backward_succeeded'] = True
            grad['SILENT_WRONG_GRADIENTS'] = bool(leaked)
        except Exception as ex:
            grad['backward_succeeded'] = False
            grad['backward_error'] = f'{type(ex).__name__}: {str(ex)[:90]}'
    except RuntimeError as ex:
        grad['raises_on_requires_grad'] = True
        grad['message'] = str(ex)[:120]
    # also: does it raise when only the MODULE weights require grad?
    st2 = make_stack(2, 8, K, D, dev, torch.float32)   # input does NOT require grad
    try:
        o2 = tri(st2, K)
        grad['weights_only_grad_path'] = ('output.requires_grad=' + str(o2.requires_grad)
                                          + ' grad_fn=' + str(o2.grad_fn is not None))
    except Exception as ex:
        grad['weights_only_grad_path'] = f'raised {type(ex).__name__}'
    for k, v in grad.items():
        print(f'  {k}: {v}')
    verdict5 = ('SAFE' if grad.get('raises_on_requires_grad')
                else ('UNSAFE - silent wrong grads' if grad.get('SILENT_WRONG_GRADIENTS')
                      else 'SAFE-ish (backward errors out)'))
    print(f'  VERDICT: {verdict5}\n')
    results['part5_gradient_safety'] = dict(detail=grad, verdict=verdict5)

    # ============ PART 1d: edge cases ============
    print('=== PART 1d: edge cases (fp32 reference) ===')
    edges = []
    D = 780
    for name, (B, S, Ke, mode) in {
        'K=1 (degenerate routing)': (2, 128, 1, 'normal'),
        'all-zero (origin) inputs': (2, 128, 5, 'zeros'),
        'tiny space components':    (2, 128, 5, 'tiny_space'),
        'large inputs (~1e2)':      (2, 128, 5, 'large'),
    }.items():
        try:
            ref, tri = build_pair(man, D, dev, torch.float32)
            st = make_stack(B, S, Ke, D, dev, torch.float32, mode=mode)
            rel, fin, nan = compare(ref, tri, st, Ke)
            ok = fin and not nan and rel < FP32_GATE
            print(f'  {name:<28} rel_norm={rel:.3e} finite={fin} nan={nan} '
                  f'-> {"PASS" if ok else "FAIL"}')
            edges.append(dict(case=name, rel=rel, finite=fin, nan=nan, passed=ok))
        except Exception as ex:
            print(f'  {name:<28} EXCEPTION {type(ex).__name__}: {str(ex)[:60]}')
            edges.append(dict(case=name, error=f'{type(ex).__name__}'))
    results['part1d_edge_cases'] = edges
    print()

    # ============ PART 1a-c + 2: correctness + speedup sweep ============
    print('=== PARTS 1a-c + 2: correctness & speedup sweep ===')
    print(f'{"seq":>5} {"B":>3} {"K":>3} {"fp32 rel":>10} {"bf16 rel":>10} '
          f'{"PyT ms":>8} {"Tri ms":>8} {"speed":>7} {"std%":>6} {"gate":>6}')
    D = 780
    seqs = [512, 2048] if a.quick else [512, 1024, 2048, 4096]
    batches = [1, 16] if a.quick else [1, 2, 4, 8, 16]
    Ks = [2, 12] if a.quick else [2, 6, 12, 24]
    sweep = []
    # vary one axis at a time around the canonical point (S=2048, B=16, K=13)
    combos = ([(s, 16, 13) for s in seqs] + [(2048, b, 13) for b in batches]
              + [(2048, 16, k) for k in Ks] + [(2048, 16, 1)])
    for S, B, K in combos:
        try:
            r32, t32 = build_pair(man, D, dev, torch.float32)
            st32 = make_stack(B, S, K, D, dev, torch.float32)
            rel32, fin32, _ = compare(r32, t32, st32, K)
            del r32, t32, st32; torch.cuda.empty_cache()

            rb, tb = build_pair(man, D, dev, torch.bfloat16)
            stb = make_stack(B, S, K, D, dev, torch.bfloat16)
            relb, finb, _ = compare(rb, tb, stb, K)
            with torch.inference_mode():
                mp, sp = bench(lambda: rb(stb, K), a.warmup, a.iters)
                mt, stv = bench(lambda: tb(stb, K), a.warmup, a.iters)
            spd = mp / mt
            stdpct = 100 * stv / mt
            gate = (rel32 < FP32_GATE) and (relb < BF16_GATE) and fin32 and finb
            print(f'{S:>5} {B:>3} {K:>3} {rel32:>10.2e} {relb:>10.2e} '
                  f'{mp:>8.4f} {mt:>8.4f} {spd:>6.2f}x {stdpct:>5.1f}% '
                  f'{"PASS" if gate else "FAIL":>6}')
            sweep.append(dict(seq=S, batch=B, K=K, fp32_rel=rel32, bf16_rel=relb,
                              pytorch_ms=mp, triton_ms=mt, speedup=spd,
                              triton_std_pct=stdpct, passed=gate))
            del rb, tb, stb; torch.cuda.empty_cache()
        except torch.cuda.OutOfMemoryError:
            print(f'{S:>5} {B:>3} {K:>3} {"OOM":>10}')
            sweep.append(dict(seq=S, batch=B, K=K, error='OOM'))
            torch.cuda.empty_cache()
        except Exception as ex:
            print(f'{S:>5} {B:>3} {K:>3} EXCEPTION {type(ex).__name__}: {str(ex)[:40]}')
            sweep.append(dict(seq=S, batch=B, K=K, error=f'{type(ex).__name__}'))
            torch.cuda.empty_cache()
    results['sweep'] = sweep

    ok_rows = [r for r in sweep if r.get('passed')]
    if ok_rows:
        sp = [r['speedup'] for r in ok_rows]
        print(f'\nspeedup across {len(ok_rows)} passing configs: '
              f'min={min(sp):.2f}x max={max(sp):.2f}x mean={sum(sp)/len(sp):.2f}x')
        unstable = [r for r in ok_rows if r['triton_std_pct'] >= 100 * STD_GATE]
        print(f'configs with std >= 3%: {len(unstable)}')
        results['speedup_min'], results['speedup_max'] = min(sp), max(sp)
    n_fail = sum(1 for r in sweep if not r.get('passed'))
    print(f'sweep failures/errors: {n_fail}/{len(sweep)}')

    json.dump(results, open(a.out, 'w'), indent=1, default=str)
    print('\nwrote', a.out)


if __name__ == '__main__':
    main()

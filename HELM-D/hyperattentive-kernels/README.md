# Hyperattentive Residual Kernels

Triton kernels for the `LAttnRes`, `TangentAttnRes`, and `TangentResidual`
hyperbolic residual methods — forward and backward, drop-in for the PyTorch
reference implementations.

## Two `lmath` backends

Each residual exists in two variants, because the two hyperbolic codebases this
work targets implement `logmap0`/`expmap0` differently. **They agree on-manifold
and diverge off it**, so they need separate Jacobians and separate kernels:

| kernel | file | convention |
|---|---|---|
| TangentResidual | `kernels/tangentres_triton_bwd.py` | pairwise-model `lmath` |
| TangentResidual | `kernels/tangentres_triton_helm.py` | decoder-model `lmath` |
| TangentAttnRes | `kernels/tangentattnres_triton_bwd.py` | pairwise-model `lmath` |
| TangentAttnRes | `kernels/tangentattnres_triton_helm.py` | decoder-model `lmath` |
| LAttnRes | `kernels/lattnres_triton_bwd.py` | both — the Lorentzian centroid does not route through `logmap0`/`expmap0`; `kernels/lattnres_helm_wrapper.py` adapts the module API |

The decoder-convention kernels reproduce that codebase's *clamped* `arcosh`
(`log(x + sqrt(max(x*x-1, 1e-9)))` with `x = clamp(a, min=1+1e-8)`) and its
leaky-clamp gradient scaling (gradients through a norm below the 1e-9 floor are
scaled by 1e-8) exactly, rather than substituting the true functions. Three
details matter and are documented in the kernel docstrings:

1. Floor constants are rebuilt in the working dtype inside the kernel — a
   Python float argument or a bare literal is typed float32 by Triton, which
   silently turns `1+1e-8` into `1.0` in the FP64 path.
2. `x*x` is forced to round before the subtraction (`max(x*x, 0)`), because the
   compiler otherwise contracts the pair into an FMA and keeps a digit torch
   discards — worth 2.5e-9 of relative error at the clamp.
3. Cubic denominators are evaluated as repeated division: `A/(n*n*n)` overflows
   fp32 at `n ~ 7e12`, and the residual stream transiently reaches
   `|x_0| ~ 1.5e13` within the first five training steps.

Set `HELM_ROOT` to a checkout of the decoder package to run the
decoder-convention benchmarks and gates:

```bash
HELM_ROOT=/path/to/helm python benchmarks/verify_helm_kernels.py
HELM_ROOT=/path/to/helm python benchmarks/bench_helm_d_unified.py --part all
python benchmarks/bench_kernel_families.py     # both backends, one shape
```

## Unified measurements on the decoder model

All numbers below come from one model, one GPU and one harness: decoder 2×
canonical (`L6_W780_A12`, 259.0M parameters, 12 residual sites, vocab 128256),
batch 4 × seq 2048, fp32, NVIDIA H200, torch 2.7.0+cu128 / triton 3.3.0.
Medians over 500 iterations after 100 warmup. Raw JSON in `results/final_*.json`.

**Operator, deepest residual site** (forward+backward):

| Method | PyTorch (ms) | Triton (ms) | Speedup |
|---|---|---|---|
| TangentResidual | 2.270 | **0.296** | **7.68×** |
| TangentAttnRes | 2.562 | **1.243** | **2.06×** |
| LAttnRes | 2.076 | **1.222** | **1.70×** |
| LResNet (baseline, no kernel) | 0.790 | — | — |
| Space-like addition | 0.337 | — | — |
| Möbius / parallel transport | 1.909¹ | — | — |

**Full training step** (forward, loss, backward, clip, optimizer step; 300 warm
steps; both arms measured):

| Method | PyTorch (ms) | Triton (ms) | Speedup | vs LResNet |
|---|---|---|---|---|
| LResNet (baseline) | 321.32 | — | — | 1.000× |
| Space-like addition | 316.00 | — | — | 0.983× |
| TangentResidual | 335.68 | **316.24** | **1.061×** | **0.984×** |
| LAttnRes | 334.34 | **324.84** | **1.029×** | 1.011× |
| TangentAttnRes | 345.01 | **333.32** | **1.035×** | 1.037× |
| Möbius / parallel transport | 333.31 | — | — | 1.037× |

With the kernel, **TangentResidual is faster end-to-end than the pairwise
baseline** (316.24 vs 321.32 ms) while remaining a richer residual. A 7.68×
operator win becomes 6.1% end-to-end because 12 residual sites are a small part
of a step dominated by attention, MLP and a 128256-way vocabulary projection.

¹ Möbius is timed on synthetic inputs of identical shape: its captured inputs at
the deepest site are non-finite, because the parallel-transport residual diverges
~1000× per block at initialisation on this architecture (fp64 layer 0 1.18 →
layer 5 4.9e28; fp32 overflows by layer 4). The substitution is recorded as
`input_source` in `results/final_op.json`.

**Backend cost comparison** (`results/kernel_families.json`, one shape, both
conventions): TangentResidual decoder/pairwise = 1.051× (+5.1%),
TangentAttnRes = 0.992× (−0.8%). The 5% premium buys the three fidelity
guarantees listed above.

## Correctness

At model scale, one full training step with each kernel, comparing the resulting
parameter update against the same step's fp32-vs-fp64 noise floor:

| Method | param-delta | fp32-vs-fp64 floor | |
|---|---|---|---|
| TangentResidual | 4.884e-05 | 6.587e-05 | PASS |
| LAttnRes | 2.802e-05 | 4.348e-05 | PASS |
| TangentAttnRes | 4.422e-05 | 5.985e-05 | PASS |

Every kernel's update is closer to its reference than fp64 is to fp32. All pass
`torch.autograd.gradcheck` in fp64 and agree with the reference autograd to
~1e-15 (fp64) across ten regimes from the origin to `|x_0| ~ 7e12`
(`benchmarks/verify_helm_kernels.py`, `results/helm_kernel_verification_dev.json`).

**A limit worth stating.** The Lorentzian centroid needs
`<x,x> = -x_0^2 + ||x_s||^2`, which at large radius is catastrophic cancellation:
the input points stop satisfying `<x,x> = -c` at all (violation 6.1e-05 in fp64
at `|x_0| ~ 7e5`, 8.2e+03 at `7e9`). Past that magnitude no implementation of the
centroid is meaningful, and the gate suite suspends comparison there rather than
widening a tolerance — reporting the measured violation instead. The
tangent-space methods never form that product and still match to ~1e-15 at
`|x_0| ~ 7e12`.

## Cost Relative to the LResNet Baseline (pairwise model)

The question these kernels exist to answer is how much a hyperbolic
attention-routed residual costs against the fast pairwise baseline.

**Full training step** — hyperbolic BERT (hidden 1536, 12 layers, 24 residual
sites), batch 8 × seq 512, fp32, H200; forward + loss + backward +
`optimizer.step()`, each configuration warmed 300 steps:

| Method                       | Training step (ms) | vs LResNet |
|------------------------------|--------------------|------------|
| LResNet baseline             | 277.86 ± 0.10      | 1.00×      |
| TangentResidual (Triton)     | 281.97 ± 0.32      | **1.01×**  |
| Space-like addition          | 283.32 ± 0.08      | 1.02×      |
| LAttnRes (Triton)            | 305.26 ± 0.12      | **1.10×**  |
| Möbius / parallel transport  | 314.47 ± 0.18      | 1.13×      |
| TangentAttnRes (Triton)      | 320.76 ± 0.41      | **1.15×**  |

With the fused kernels the routed residuals **bracket Möbius (parallel
transport) addition**, a standard hyperbolic baseline: LAttnRes is cheaper than
it, TangentAttnRes within 2 points. TangentResidual is within noise of the
baseline and marginally cheaper than space-like addition.

**Operator in isolation**, forward+backward, HELM-D 2× canonical shape
(B=16, S=2048, K=13, D=781, fp32):

| Method                       | fwd+bwd (ms) | vs LResNet |
|------------------------------|--------------|------------|
| TangentResidual (Triton)     | 0.675        | **0.34×**  |
| Space-like addition          | 1.151        | **0.57×**  |
| LResNet (PyTorch, baseline)  | 2.009        | 1.00×      |
| TangentResidual (PyTorch)    | 3.661        | 1.82×      |
| LAttnRes (Triton)            | 4.526        | **2.25×**  |
| TangentAttnRes (Triton)      | 4.581        | **2.28×**  |
| Möbius / parallel transport  | 7.557        | 3.76×      |
| LAttnRes (PyTorch)           | 7.781        | 3.87×      |
| TangentAttnRes (PyTorch)     | 9.780        | 4.87×      |

At the operator level the kernelled routed residuals (2.25× / 2.28×) are
**cheaper than Möbius addition** (3.76×) despite reading K=13 vectors where it
reads two. Unfused they cost 3.87× / 4.87× — the same class as Möbius itself, so
the kernels are what move them below it. Space-like addition is *faster* than
LResNet (0.57×) because it skips the Lorentzian renormalisation.

The operator comparison is deliberately not input-matched: LResNet reads two
vectors while the routed residuals read the whole K=13 stack. A 2.3× cost for
6.5× the input is sublinear, and the residual gap is inherent to the method —
fusion removes redundant traffic, not the stack.

**These methods are only close to the baseline when the kernel is used.**
Without it, measured in the same job against the same baseline, they cost
1.82× (TangentResidual), 3.87× (LAttnRes) and 4.87× (TangentAttnRes).

Baselines (`kernels/baseline_residuals.py`) are PyTorch references built from
the manifold's own primitives, not kernels: space-like addition is
`projx(x + y)` (add the space components, recompute the time component from the
hyperboloid constraint); Möbius addition is
`expmap_x(PT_{o→x}(logmap_o(y)))`.

## Speedup vs the PyTorch Reference

Same shape, fp32, H200:

| Method          | PyTorch (ms) | Triton (ms) | Speedup |
|-----------------|--------------|-------------|---------|
| TangentResidual | 3.663        | 0.675       | 5.42×   |
| TangentAttnRes  | 9.788        | 4.583       | 2.14×   |
| LAttnRes        | 7.776        | 4.540       | 1.71×   |

All three pass `torch.autograd.gradcheck` at fp64 (machine precision), and agree
with the reference implementation's own autograd to ~1e-16 in fp64 and ~1e-7 in
fp32. For the two routed residuals the routing-bias gradient vanishes exactly
(`0.0`), as softmax shift-invariance requires — used as an independent check on
the softmax branch of the backward.

## End-to-End Training Step (TangentResidual)

Hyperbolic BERT (bert_base_2x, 24 residual sites, batch 8 × seq 512):

| Regime      | PyTorch (ms) | Triton (ms) | Speedup |
|-------------|--------------|-------------|---------|
| Random init | 271.069      | 247.269     | 1.098×  |
| Warmed      | 269.200      | 246.337     | 1.093×  |

The two regimes matter because at random init this model's Lorentz radius
saturates (~1.1e4 at the deepest sites). "Warmed" is after 300 optimizer steps,
which brings every site out of that regime (0/24 saturated, deepest ~6e2). The
speedup survives, so it is not an artifact of the degenerate init.

## Requirements

- PyTorch >= 2.7.0
- Triton >= 3.3.0
- CUDA >= 12.8
- Tested on H200 (Hopper) and B200 (Blackwell)

## Usage

The forward+backward classes carry a `Full` suffix to distinguish them from the
forward-only classes of the same operator, which are kept unchanged:

```python
from kernels import (TritonTangentResidual,      # fwd+bwd, parameter-free
                     TritonTangentAttnResFull,   # fwd+bwd
                     TritonLAttnResFull)         # fwd+bwd

# Drop-in replacements for the PyTorch versions, with autograd support.
layer = TritonTangentAttnResFull(manifold, dim=781).load_from(reference_module)
output = layer(all_outputs, end_idx)
# gradients flow through normally via a custom torch.autograd.Function
output.backward(grad)
```

`load_from` copies the reference module's parameters *and* its post-processing
configuration (`use_scale`, `scale`, `manifold_out`). It raises rather than
silently producing a wrong result when handed a configuration the kernel does
not implement — `num_heads != 1`, `learnable_tau`, or `layer_scale_route`.

The forward-only classes (`TritonLAttnRes`, `TritonTangentAttnRes`) remain
available and raise `RuntimeError` if given inputs that require grad.

## Caveats

- **LAttnRes and TangentResidual at large radius.** At `||s|| ~ 1e2+` both the
  kernel and the reference hit catastrophic cancellation in the Lorentz inner
  product `-t² + ||s||²`, whose two terms are individually O(r²) while their
  difference is O(1). This is a formulation-level conditioning issue, not a
  kernel bug. Measured: the kernel differs from the fp32 reference by 2.2e-2 in
  the input gradient, while the fp32 reference differs from its **own fp64
  value** by 1.0e-1 with no kernel involved. Same order — in this regime
  neither implementation is reliable. This is not a claim that the kernel is
  exonerated with a wide margin.
- **TangentAttnRes is immune** to the above: origin tangent vectors have zero
  time component, so the Minkowski norm reduces to `||v_space||²` with nothing
  to cancel. It agrees to 4.9e-15 on comparable inputs.
- **Reference bug in `lmath._logmap0`.** It clamps the *argument* of `acosh` to
  `1+1e-8` but leaves the denominator `sqrt(alpha² - 1)` unclamped, so the
  numerator is inflated while the denominator keeps shrinking. Gradients are up
  to **845× too large** below `||s|| ~ 1e-5` and non-finite below ~1e-8. The
  kernel clamps the denominator too, bounding its error at 1.41×. This is a
  reference-side bug that affects any code path using the PyTorch
  implementation, and hyperbolic embeddings are commonly initialised near the
  origin — precisely the affected regime.

## Reproducing

The benchmarks compare against the PyTorch reference implementations, which live
in the model repos rather than here. Point them at your checkouts:

```bash
export HELM_PATH=/path/to/helm                       # LAttnRes, Lorentz manifold
export HYPERBOLIC_LLM_PATH=/path/to/hyperbolic_llm   # TangentResidual, TangentAttnRes, BertModel

python benchmarks/gradcheck_all.py       --out results/gradcheck_results.json
python benchmarks/fwdbwd_bench.py        --out results/fwdbwd_bench.json
python benchmarks/e2e_train_bench.py     --config bert_base_2x.json --warm-steps 300 \
                                         --out results/e2e_train_results.json
python benchmarks/lresnet_comparison.py  --out results/lresnet_comparison.json
```

- `benchmarks/gradcheck_all.py` — fp64 gradcheck plus agreement against the
  reference's own autograd, for all three kernels.
- `benchmarks/fwdbwd_bench.py` — forward+backward wall clock (the first table).
- `benchmarks/lresnet_comparison.py` — all four methods against the LResNet
  baseline, op-level and full training step, measured back-to-back in one
  process so no ratio mixes runs (the two tables at the top).
- `benchmarks/e2e_train_bench.py` — end-to-end training step. Checks gradient
  equivalence *before* timing, against the model's own fp32-vs-fp64 conditioning
  floor rather than a fixed threshold: at random init this model's fp32
  gradients disagree with their own fp64 values on 197/197 parameters, so a
  fixed 1e-4 gate is unpassable by any implementation.

Earlier forward-only harnesses (`sanity_kernel.py`, `airtight_bench.py`,
`e2e_helmd.py`) and their results remain in place.

`--warm-steps` on the end-to-end harness is load-bearing, not cosmetic: with a
short warm-up (20 steps) the model gets *more* saturated, not less — 18/24 sites
against 4+ at init — before longer training pulls it out (0/24 at the documented
300).

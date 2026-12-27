"""TangentAttnRes forward+backward Triton kernel, HELM `lmath` convention.

Companion to `tangentattnres_triton_bwd.py` (hyperbolic BERT convention).

Reference: `helm/hypercore/nn/conv/conv_util_layers.py::TangentAttnRes`

    active = all_outputs[..., :end_idx, :]      # TANGENT vectors already
    logits = self.weight(active)                # nn.Linear(dim+1, 1)
    p      = softmax(logits, dim=-2)
    v      = (p * active).sum(dim=-2)
    out    = lmath.expmap0(v, k=c)

Because `to_tangent` (logmap0) is applied at the CALL SITE, this kernel never
touches logmap0 -- only `expmap0` differs from the BERT variant. The routing
half (linear scorer + softmax + weighted mean) is convention-independent and
its Jacobians are unchanged:

    d_i      = p_i (c_i - m),   c_i = du . a_i,   m = du . v
    grad_a_i = p_i * du + d_i * w
    grad_w   = sum_i d_i a_i          (reduced outside the kernel, not atomics)
    grad_b   = sum_i d_i              (identically 0, softmax shift invariance)

with `du = d(loss)/d(v)` through HELM's expmap0:

    q   = -v0^2 + ||v_s||^2,  n = sqrt(max(q, 1e-9))   <- MINKOWSKI norm
    n_c = min(n, 50),  d = n_c/sk
    P    = g0*(sh + ch*v0/n - sk*sh*v0/n^2) + ch*S/n - sk*sh*S/n^2
    du_i = P * dn/dv_i + sk*sh*g_i/n,   dn/dv_0 = -L*v0/n,  dn/dv_j = L*v_j/n

    L = 1 if q >= 1e-9 else 1e-8: HELM's `utils.sqrt` clamps with LeakyClamp,
    whose backward leaks a 1e-8-scaled gradient below the floor.

At v0 = 0 this reduces to the simpler space-only form, which is why it is easy
to write the specialised version by mistake -- it is correct on tangent input
and wrong under gradcheck, which perturbs v0 freely.

Part of the hyperattentive-kernels project. MIT licensed; see LICENSE.
"""
import math

import torch
import torch.nn as nn

import triton
import triton.language as tl
from triton.language.extra import libdevice

SQRT_ARG_MIN = 1e-9
EXPMAP_NORM_MAX = 50.0


@triton.jit
def _tar_helm_fwd(
    STACK, WPROJ, BIAS, OUT, WTS,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    sk, max_norm,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr, FP64: tl.constexpr,
):
    """Fused forward: routing softmax, tangent mean, HELM expmap0.

    Grid (n_rows,). The (K, D) tangent tile is loaded once and the logits,
    softmax and weighted mean all stay in registers; `wts` is stored so the
    backward need not recompute the softmax.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return
    d_off = tl.arange(0, BLOCK_D)
    k_off = tl.arange(0, BLOCK_K)
    d_mask = d_off < D
    k_mask = k_off < K
    m2 = k_mask[:, None] & d_mask[None, :]

    ptrs = STACK + row * K * D + k_off[:, None] * D + d_off[None, :]
    if FP64:
        tile = tl.load(ptrs, mask=m2, other=0.0).to(tl.float64)
        w = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float64)
        b = tl.load(BIAS).to(tl.float64)
    else:
        tile = tl.load(ptrs, mask=m2, other=0.0).to(tl.float32)
        w = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(BIAS).to(tl.float32)

    logits = tl.sum(tile * w[None, :], axis=1) + b
    logits = tl.where(k_mask, logits, float('-inf'))
    mx = tl.max(logits, axis=0)
    e = tl.where(k_mask, tl.exp(logits - mx), 0.0)
    wts = e / tl.sum(e, axis=0)

    v = tl.sum(tile * wts[:, None], axis=0)

    # HELM's _norm is the MINKOWSKI norm sqrt(-v0^2 + ||v_s||^2), not the
    # Euclidean norm of the space part. The two coincide for a true tangent
    # vector (v0 = 0) but not once v0 is perturbed, which is exactly what
    # gradcheck does -- so the Minkowski form is used throughout.
    v0 = tl.sum(tl.where(d_off == 0, v, 0.0), axis=0)
    sp_sq = tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0), axis=0)
    # 1e-9 floor built in the working dtype: a Python float argument or a bare
    # literal is typed float32 by Triton, which shifts the floor in FP64.
    sqrt_min = (v0 * 0.0 + 1.0) / 1000000000.0
    n = tl.sqrt(tl.maximum(-v0 * v0 + sp_sq, sqrt_min))
    n_c = tl.minimum(n, max_norm)
    d = n_c / sk
    sh_f = libdevice.sinh(d)
    r_v = sk * sh_f * v / n_c
    r_v0 = sk * sh_f * v0 / n_c
    t = sk * libdevice.cosh(d) + r_v0
    out = tl.where(d_off == 0, t, r_v)

    tl.store(OUT + row * D + d_off, out.to(OUT.dtype.element_ty), mask=d_mask)
    tl.store(WTS + row * K + k_off, wts.to(WTS.dtype.element_ty), mask=k_mask)


@triton.jit
def _tar_helm_bwd(
    STACK, WPROJ, WTS, GOUT, GSTACK, DVEC,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    sk, max_norm,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr, FP64: tl.constexpr,
):
    """Fused backward: HELM expmap0, then the routing softmax.

    Correctness invariants:
      * expmap0's `du_0` is nonzero even though the tangent input has zero time
        component -- the output's time is `l_v + r_v_0` and `d(r_v_0)/d(v_0)`
        does not vanish.
      * Outside the clamp at 50 the bracket term drops and the gradient is a
        plain scale.
      * grad_bias is identically zero; it is computed, not assumed, and used as
        a free correctness check.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return
    d_off = tl.arange(0, BLOCK_D)
    k_off = tl.arange(0, BLOCK_K)
    d_mask = d_off < D
    k_mask = k_off < K
    m2 = k_mask[:, None] & d_mask[None, :]

    ptrs = STACK + row * K * D + k_off[:, None] * D + d_off[None, :]
    if FP64:
        tile = tl.load(ptrs, mask=m2, other=0.0).to(tl.float64)
        wts = tl.load(WTS + row * K + k_off, mask=k_mask, other=0.0).to(tl.float64)
        g = tl.load(GOUT + row * D + d_off, mask=d_mask, other=0.0).to(tl.float64)
        w = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float64)
    else:
        tile = tl.load(ptrs, mask=m2, other=0.0).to(tl.float32)
        wts = tl.load(WTS + row * K + k_off, mask=k_mask, other=0.0).to(tl.float32)
        g = tl.load(GOUT + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        w = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float32)

    v = tl.sum(tile * wts[:, None], axis=0)

    # ---- HELM expmap0 backward ----
    v0 = tl.sum(tl.where(d_off == 0, v, 0.0), axis=0)
    sp_sq = tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0), axis=0)
    one = v0 * 0.0 + 1.0
    sqrt_min = one / 1000000000.0
    q = -v0 * v0 + sp_sq
    n = tl.sqrt(tl.maximum(q, sqrt_min))
    # utils.sqrt clamps through LeakyClamp, which stays in the autograd graph:
    # below the floor the derivative through the norm is scaled by 1e-8.
    leak = tl.where(q >= sqrt_min, one, one / 100000000.0)
    inside = n <= max_norm
    n_c = tl.minimum(n, max_norm)
    d = n_c / sk
    sh = libdevice.sinh(d)
    ch = libdevice.cosh(d)
    g0 = tl.sum(tl.where(d_off == 0, g, 0.0), axis=0)
    S = tl.sum(tl.where(d_mask & (d_off != 0), g * v, 0.0), axis=0)

    # With the Minkowski norm, dn/dv0 = -v0/n and dn/dv_j = v_j/n, so the time
    # component participates in every row of the Jacobian. `P` collects the
    # dn/dv coefficient shared by all components.
    # Divide twice rather than squaring the denominator: n*n overflows fp32 at
    # n ~ 1.8e19 and the intermediate products can overflow far sooner.
    v0_n = v0 / n
    S_n = S / n
    P = (g0 * (sh + ch * v0_n - (sk * sh * v0_n) / n)
         + ch * S_n - (sk * sh * S_n) / n)
    dn_dv = leak * tl.where(d_off == 0, -v0 / n, v / n)
    du_in = P * dn_dv + sk * sh * g / n
    # Outside the clamp n_c is constant in v, so only the direct term survives.
    du_out = sk * sh * g / max_norm
    du = tl.where(inside, du_in, du_out)
    du = tl.where(d_mask, du, 0.0)

    # ---- routing softmax backward (convention-independent) ----
    c_k = tl.sum(tile * du[None, :], axis=1)
    m = tl.sum(wts * c_k, axis=0)
    dlogit = tl.where(k_mask, wts * (c_k - m), 0.0)

    gstack = wts[:, None] * du[None, :] + dlogit[:, None] * w[None, :]
    tl.store(GSTACK + row * K * D + k_off[:, None] * D + d_off[None, :],
             gstack.to(GSTACK.dtype.element_ty), mask=m2)
    tl.store(DVEC + row * K + k_off, dlogit.to(DVEC.dtype.element_ty), mask=k_mask)


def _check_inputs(*tensors):
    """Validate device and dtype agreement before launching."""
    ref = tensors[0]
    if not ref.is_cuda:
        raise RuntimeError('Triton kernels require CUDA tensors; got '
                           f'{ref.device}.')
    for t in tensors[1:]:
        if t.device != ref.device:
            raise ValueError(f'device mismatch: {ref.device} vs {t.device}')
        if t.dtype != ref.dtype:
            raise ValueError(f'dtype mismatch: {ref.dtype} vs {t.dtype}')


class _TangentAttnResHelmFn(torch.autograd.Function):
    """autograd.Function for HELM-convention TangentAttnRes."""

    @staticmethod
    def forward(ctx, stack, weight, bias, c, max_norm):
        _check_inputs(stack, weight, bias)
        *lead, K, D = stack.shape
        n_rows = 1
        for s in lead:
            n_rows *= s
        st = stack.reshape(n_rows, K, D).contiguous()
        w = weight.reshape(-1).contiguous()
        b = bias.reshape(())
        out = torch.empty((n_rows, D), device=stack.device, dtype=st.dtype)
        wts = torch.empty((n_rows, K), device=stack.device, dtype=st.dtype)
        BLOCK_D = triton.next_power_of_2(D)
        BLOCK_K = triton.next_power_of_2(K)
        fp64 = st.dtype == torch.float64
        sk = float(math.sqrt(c))
        _tar_helm_fwd[(n_rows,)](
            st, w, b, out, wts, n_rows, K, D, sk, max_norm,
            BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4)
        ctx.save_for_backward(st, w, wts)
        ctx.cfg = (n_rows, K, D, sk, max_norm, BLOCK_D, BLOCK_K, fp64,
                   tuple(lead))
        return out.reshape(*lead, D)

    @staticmethod
    def backward(ctx, grad_output):
        st, w, wts = ctx.saved_tensors
        n_rows, K, D, sk, max_norm, BLOCK_D, BLOCK_K, fp64, lead = ctx.cfg
        go = grad_output.reshape(n_rows, D).contiguous().to(st.dtype)
        gstack = torch.empty_like(st)
        dvec = torch.empty((n_rows, K), device=st.device, dtype=st.dtype)
        _tar_helm_bwd[(n_rows,)](
            st, w, wts, go, gstack, dvec, n_rows, K, D, sk, max_norm,
            BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4)
        gw = torch.einsum('rk,rkd->d', dvec, st).reshape(1, D)
        gb = dvec.sum().reshape(1)
        return gstack.reshape(*lead, K, D), gw, gb, None, None


def tangentattnres_helm_triton(stack, weight, bias, c=1.0,
                               max_norm=EXPMAP_NORM_MAX):
    """Functional entry point, HELM `lmath` convention.

    Args:
        stack:  (..., K, D) TANGENT vectors (logmap0 applied at the call site).
        weight: (1, D) routing projection weight.
        bias:   (1,) routing projection bias.
        c:      manifold curvature.

    Returns:
        (..., D) Lorentz points.
    """
    return _TangentAttnResHelmFn.apply(stack, weight, bias, c, max_norm)


class TritonTangentAttnResHelm(nn.Module):
    """Drop-in for HELM's `TangentAttnRes`.

    Mirrors the reference interface: `to_tangent` for the call site, and
    `forward(all_outputs, end_idx)`. The optional `manifold_out` rescale is
    applied here, as the reference does it.
    """

    def __init__(self, manifold, dim, manifold_out=None):
        super().__init__()
        self.manifold = manifold
        self.manifold_out = manifold_out
        self.weight = nn.Linear(dim + 1, 1)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)

    def to_tangent(self, x):
        """Map a manifold point into the origin tangent space.

        Delegates to whichever `helm` package is importable, so the wrapper
        follows the caller's checkout rather than pinning a path.
        """
        from helm.hypercore.manifolds import lmath
        return lmath.logmap0(x, k=self.manifold.c, is_tan_normalize=False)

    @torch.no_grad()
    def load_from(self, mod):
        self.weight.weight.copy_(mod.weight.weight)
        self.weight.bias.copy_(mod.weight.bias)
        self.manifold = mod.manifold
        self.manifold_out = getattr(mod, 'manifold_out', None)
        return self

    def forward(self, all_outputs, end_idx=None):
        if end_idx is not None:
            all_outputs = all_outputs[..., :end_idx, :]
        c = self.manifold.c
        cv = float(c.item()) if torch.is_tensor(c) else float(c)
        out = tangentattnres_helm_triton(all_outputs, self.weight.weight,
                                         self.weight.bias, c=cv)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / c).sqrt()
        return out

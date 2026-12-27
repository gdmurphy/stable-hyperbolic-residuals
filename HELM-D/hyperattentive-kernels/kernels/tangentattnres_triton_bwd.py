"""TangentAttnRes forward AND backward Triton kernels (Track 2).

The paper's central method. Extends the forward-only kernel with a fused
backward so the op is training-capable.

Reference forward (modeling.py::TangentAttnRes.forward):

    active = all_outputs[..., :end_idx, :]     # TANGENT vectors, time comp 0
    logits = self.weight(active)               # nn.Linear(dim, 1)
    p      = softmax(logits, dim=-2)
    v      = (p * active).sum(dim=-2)
    x      = manifold.expmap0(v)
    if manifold_out is not None:
        x = x * (manifold_out.k / manifold.k).sqrt()

Backward, derived from that (NOT from the brief's sketch -- see the Track 1
note in BACKWARD_RESULTS.md for why deriving from the source matters):

  Let `du = dL/dv`, obtained by differentiating expmap0+project:
      G_d   = g_d + g_0 * out_space_d / t             (d >= 1; t recomputed by project)
      A     = sum_{d>=1} G_d v_d
      sp    = d/dnomin [ sinh(min(nomin,C)) / nomin ]
            = (cosh(nomin)*nomin - sinh(nomin)) / nomin^2      nomin <  C
            = -sinh(C) / nomin^2                                nomin >= C
      coef  = A * sp / nomin        (zero when the eps clamp on `inner` is active,
                                     since then nomin is constant in v)
      du_d  = scale * G_d + coef * v_d        (d >= 1)
      du_0  = -coef * v_0                     (Minkowski: d(inner)/dv_0 = -2 v_0)

  Then through the softmax-weighted mean, with c_i = du . a_i and m = du . v:
      d_i          = p_i (c_i - m)
      grad_a_{i,:} = p_i * du + d_i * w
      grad_w       = sum_i d_i a_i
      grad_b       = sum_i d_i            (analytically 0 -- softmax is shift
                                           invariant; used as a free check)

`grad_w` is reduced OUTSIDE the kernel as an einsum over the saved per-row
`d_i`, rather than atomically accumulating into a (D,) buffer -- with ~32k rows
that would serialise 32k atomics onto each of D addresses.

The three forward subtleties from the forward-only kernel all still apply and
are differentiated as written: the norm is MINKOWSKI (-v0^2 + ...), the
clamp_max happens AFTER dividing by the unclamped norm, and `project` discards
the computed time component and recomputes it from the space part.
"""
import torch
import torch.nn as nn

import triton
import triton.language as tl
from triton.language.extra import libdevice


# --------------------------------------------------------------------------
# forward: same math as the forward-only kernel, but also saves the softmax
# weights so the backward need not recompute them.
# --------------------------------------------------------------------------
@triton.jit
def _tar_fwd(
    STACK, WPROJ, BIAS, OUT, WTS,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    k_curv, max_norm, eps,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr, FP64: tl.constexpr,
):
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
        w_proj = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float64)
        b = tl.load(BIAS).to(tl.float64)
    else:
        tile = tl.load(ptrs, mask=m2, other=0.0).to(tl.float32)
        w_proj = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float32)
        b = tl.load(BIAS).to(tl.float32)

    logits = tl.sum(tile * w_proj[None, :], axis=1) + b
    logits = tl.where(k_mask, logits, float('-inf'))
    mx = tl.max(logits, axis=0)
    e = tl.where(k_mask, tl.exp(logits - mx), 0.0)
    wts = e / tl.sum(e, axis=0)

    v = tl.sum(tile * wts[:, None], axis=0)

    v0 = tl.sum(tl.where(d_off == 0, v, 0.0), axis=0)
    sp_sq = tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0), axis=0)
    inner = -v0 * v0 + sp_sq
    nomin = tl.sqrt(tl.maximum(inner, eps))
    n_c = tl.minimum(nomin, max_norm)
    scale = libdevice.sinh(n_c) / nomin
    out_space = tl.where(d_off != 0, scale * v, 0.0)
    t = tl.sqrt(k_curv + tl.sum(tl.where(d_mask & (d_off != 0),
                                         out_space * out_space, 0.0), axis=0))
    out = tl.where(d_off == 0, t, out_space)

    tl.store(OUT + row * D + d_off, out.to(OUT.dtype.element_ty), mask=d_mask)
    tl.store(WTS + row * K + k_off, wts.to(WTS.dtype.element_ty), mask=k_mask)


# --------------------------------------------------------------------------
# backward
# --------------------------------------------------------------------------
@triton.jit
def _tar_bwd(
    STACK, WPROJ, WTS, GOUT, GSTACK, DVEC,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    k_curv, max_norm, eps,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr, FP64: tl.constexpr,
):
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
        w_proj = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float64)
    else:
        tile = tl.load(ptrs, mask=m2, other=0.0).to(tl.float32)
        wts = tl.load(WTS + row * K + k_off, mask=k_mask, other=0.0).to(tl.float32)
        g = tl.load(GOUT + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        w_proj = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float32)

    # recompute v (cheaper than storing it; the tile is loaded anyway)
    v = tl.sum(tile * wts[:, None], axis=0)

    v0 = tl.sum(tl.where(d_off == 0, v, 0.0), axis=0)
    sp_sq = tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0), axis=0)
    inner = -v0 * v0 + sp_sq
    eps_clamped = inner < eps
    nomin = tl.sqrt(tl.maximum(inner, eps))
    n_c = tl.minimum(nomin, max_norm)
    sh = libdevice.sinh(n_c)
    ch = libdevice.cosh(n_c)
    scale = sh / nomin
    out_space = tl.where(d_off != 0, scale * v, 0.0)
    t = tl.sqrt(k_curv + tl.sum(tl.where(d_mask & (d_off != 0),
                                         out_space * out_space, 0.0), axis=0))

    # project's recomputed time component feeds gradient back into out_space
    g_t = tl.sum(tl.where(d_off == 0, g, 0.0), axis=0)
    G = tl.where(d_mask & (d_off != 0), g + g_t * out_space / t, 0.0)

    # d/dnomin [ sinh(min(nomin, C)) / nomin ]
    sp = tl.where(nomin < max_norm,
                  (ch * nomin - sh) / (nomin * nomin),
                  -sh / (nomin * nomin))
    A = tl.sum(tl.where(d_mask & (d_off != 0), G * v, 0.0), axis=0)
    # inside the eps clamp nomin is constant in v, so its derivative vanishes
    coef = tl.where(eps_clamped, 0.0, A * sp / nomin)

    du = tl.where(d_off == 0, -coef * v0, scale * G + coef * v)
    du = tl.where(d_mask, du, 0.0)

    # through the softmax-weighted mean
    c = tl.sum(tile * du[None, :], axis=1)
    m = tl.sum(wts * c, axis=0)
    dlogit = tl.where(k_mask, wts * (c - m), 0.0)

    gstack = wts[:, None] * du[None, :] + dlogit[:, None] * w_proj[None, :]
    tl.store(GSTACK + row * K * D + k_off[:, None] * D + d_off[None, :],
             gstack.to(GSTACK.dtype.element_ty), mask=m2)
    tl.store(DVEC + row * K + k_off, dlogit.to(DVEC.dtype.element_ty), mask=k_mask)


class _TangentAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stack, weight, bias, k_curv, max_norm, eps):
        assert stack.is_cuda, 'Triton kernel requires CUDA'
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
        _tar_fwd[(n_rows,)](
            st, w, b, out, wts, n_rows, K, D,
            float(k_curv), float(max_norm), float(eps),
            BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4,
        )
        ctx.save_for_backward(st, w, wts)
        ctx.cfg = (n_rows, K, D, float(k_curv), float(max_norm), float(eps),
                   BLOCK_D, BLOCK_K, fp64, tuple(lead))
        return out.reshape(*lead, D)

    @staticmethod
    def backward(ctx, gout):
        st, w, wts = ctx.saved_tensors
        (n_rows, K, D, k_curv, max_norm, eps,
         BLOCK_D, BLOCK_K, fp64, lead) = ctx.cfg
        go = gout.reshape(n_rows, D).contiguous().to(st.dtype)
        gstack = torch.empty_like(st)
        dvec = torch.empty((n_rows, K), device=st.device, dtype=st.dtype)
        _tar_bwd[(n_rows,)](
            st, w, wts, go, gstack, dvec, n_rows, K, D,
            k_curv, max_norm, eps,
            BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4,
        )
        # grad_w = sum over rows and slots of d_i * a_i; grad_b = sum of d_i.
        # Done here rather than with atomics inside the kernel: with n_rows in
        # the tens of thousands, atomic accumulation onto D addresses serialises.
        gw = torch.einsum('rk,rkd->d', dvec, st).reshape(1, D)
        gb = dvec.sum().reshape(1)
        return gstack.reshape(*lead, K, D), gw, gb, None, None, None


def tangentattnres_triton(stack, weight, bias, k_curv=1.0, max_norm=10.0, eps=1e-8):
    return _TangentAttnResFn.apply(stack, weight, bias, k_curv, max_norm, eps)


class TritonTangentAttnResFull(nn.Module):
    """Drop-in for TangentAttnRes, forward AND backward.

    Interface mirrors the reference: `forward(all_outputs, end_idx)` where
    `all_outputs` already holds TANGENT vectors. The optional `manifold_out`
    rescale is applied in the wrapper, exactly as the reference does it -- the
    LAttnRes kernel's dropped-scale bug is why this is explicit.
    """

    def __init__(self, manifold, dim, manifold_out=None, max_norm=10.0, eps=1e-8):
        super().__init__()
        self.manifold = manifold
        self.manifold_out = manifold_out
        self.weight = nn.Linear(dim, 1)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)
        self.max_norm = max_norm
        self.eps = eps

    def to_tangent(self, x):
        return self.manifold.logmap0(x)

    @torch.no_grad()
    def load_from(self, mod):
        self.weight.weight.copy_(mod.weight.weight)
        self.weight.bias.copy_(mod.weight.bias)
        self.manifold_out = getattr(mod, 'manifold_out', None)
        return self

    def forward(self, all_outputs, end_idx=None):
        if end_idx is not None:
            all_outputs = all_outputs[..., :end_idx, :]
        k = self.manifold.k
        k = float(k.item()) if torch.is_tensor(k) else float(k)
        x = tangentattnres_triton(all_outputs, self.weight.weight,
                                  self.weight.bias, k_curv=k,
                                  max_norm=self.max_norm, eps=self.eps)
        if self.manifold_out is not None:
            x = x * (self.manifold_out.k / self.manifold.k).sqrt()
        return x

"""Forward-only Triton kernel for TangentAttnRes (Spec 2 Part 2).

Reference: the PyTorch TangentAttnRes module and its `lmath` exponential map.
The caller passes a stack ALREADY in tangent space (each output logmap0'd once when
produced), so this op does not logmap0 anything.

Fused per (batch, position) row:
    logits[k] = W . stack[k] + b                       k = 0..K-1
    w         = softmax(logits) over k
    v[d]      = sum_k w[k] * stack[k, d]
    -- expmap0 (lmath._expmap0), exactly as the reference does it:
    inner     = -v0^2 + sum_{d>=1} v[d]^2              MINKOWSKI, not Euclidean
    nomin     = sqrt(max(inner, 1e-8))
    u         = v / nomin                              normalize BEFORE clamping
    n_c       = min(nomin, 10.0)                       clamp_max(10.) -> no cosh overflow
    r_v       = sinh(n_c) * u
    -- project (lmath._project) DISCARDS the computed time component:
    out_space = r_v[1:]  =  sinh(n_c) * v[1:] / nomin
    out_time  = sqrt(k + ||out_space||^2)

Three easy-to-miss details, all replicated above:
  1. the norm is Minkowski (-v0^2 + ...), so a nonzero time component changes it;
  2. clamp_max(10.) happens AFTER the division by the unclamped norm;
  3. project throws away `cosh(n_c) + r_v[0]` and recomputes time from the space part.

Unlike LAttnRes this module has NO use_scale -- only an optional manifold_out rescale,
applied in the wrapper (the LAttnRes kernel's missing-scale bug informed this).

FORWARD ONLY: no autograd, guarded to fail loudly.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl
# Triton 3.3.0 exposes no hyperbolic sine at the language level. libdevice's is CUDA's
# __nv_sinh -- the same routine torch.sinh dispatches to on CUDA -- so this matches the
# reference rather than approximating it. A hand-rolled (exp(x)-exp(-x))/2 would cancel
# catastrophically at the eps floor (n_c ~ 1e-4 => ~5e-4 relative error), missing the
# 1e-6 fp32 gate.
from triton.language.extra import libdevice


@triton.jit
def _tangentattnres_fwd(
    STACK, WPROJ, BIAS, OUT,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    k_curv, max_norm, eps,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    row = tl.program_id(0)
    if row >= n_rows:
        return

    d_off = tl.arange(0, BLOCK_D)
    k_off = tl.arange(0, BLOCK_K)
    d_mask = d_off < D
    k_mask = k_off < K

    # ---- single load of the (K, D) tangent tile
    ptrs = STACK + row * K * D + k_off[:, None] * D + d_off[None, :]
    tile = tl.load(ptrs, mask=k_mask[:, None] & d_mask[None, :], other=0.0).to(tl.float32)

    # ---- logits + softmax over k, entirely in registers
    w_proj = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float32)
    b = tl.load(BIAS).to(tl.float32)
    logits = tl.sum(tile * w_proj[None, :], axis=1) + b
    logits = tl.where(k_mask, logits, float('-inf'))
    m = tl.max(logits, axis=0)
    e = tl.where(k_mask, tl.exp(logits - m), 0.0)
    wts = e / tl.sum(e, axis=0)

    # ---- weighted tangent mean (tile already resident)
    v = tl.sum(tile * wts[:, None], axis=0)

    # ---- expmap0, matching lmath._expmap0 + _project
    v0 = tl.sum(tl.where(d_off == 0, v, 0.0), axis=0)
    sp_sq = tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0), axis=0)
    inner = -v0 * v0 + sp_sq
    nomin = tl.sqrt(tl.maximum(inner, eps))
    n_c = tl.minimum(nomin, max_norm)
    scale = libdevice.sinh(n_c) / nomin                       # sinh(clamped)/unclamped
    out_space = tl.where(d_off != 0, scale * v, 0.0)
    # project: recompute the time component from the space part
    t = tl.sqrt(k_curv + tl.sum(tl.where(d_mask & (d_off != 0),
                                         out_space * out_space, 0.0), axis=0))
    out = tl.where(d_off == 0, t, out_space)

    tl.store(OUT + row * D + d_off, out.to(OUT.dtype.element_ty), mask=d_mask)


def tangentattnres_forward_triton(stack, weight, bias, k_curv=1.0,
                                  max_norm=10.0, eps=1e-8):
    """stack: (..., K, D) TANGENT vectors. Returns (..., D) on the hyperboloid."""
    assert stack.is_cuda, 'Triton kernel requires CUDA'
    *lead, K, D = stack.shape
    n_rows = 1
    for s in lead:
        n_rows *= s
    st = stack.reshape(n_rows, K, D).contiguous()
    out = torch.empty((n_rows, D), device=stack.device, dtype=stack.dtype)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_K = triton.next_power_of_2(K)
    _tangentattnres_fwd[(n_rows,)](
        st, weight.reshape(-1).contiguous(), bias.reshape(()), out,
        n_rows, K, D,
        float(k_curv), float(max_norm), float(eps),
        BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K,
        num_warps=8 if BLOCK_D >= 1024 else 4,
    )
    return out.reshape(*lead, D)


class TritonTangentAttnRes(nn.Module):
    """Forward-only drop-in for TangentAttnRes. Interface: forward(all_outputs, end_idx)."""

    def __init__(self, manifold, dim, manifold_out=None, max_norm=10.0, eps=1e-8):
        super().__init__()
        self.manifold = manifold
        self.manifold_out = manifold_out
        self.weight = nn.Linear(dim, 1)
        self.max_norm = max_norm
        self.eps = eps

    @torch.no_grad()
    def load_from(self, mod):
        self.weight.weight.copy_(mod.weight.weight)
        self.weight.bias.copy_(mod.weight.bias)
        self.manifold_out = getattr(mod, 'manifold_out', None)
        return self

    def forward(self, all_outputs, end_idx):
        if torch.is_grad_enabled() and all_outputs.requires_grad:
            raise RuntimeError(
                'TritonTangentAttnRes is FORWARD-ONLY: no backward is implemented. '
                'Use under torch.inference_mode()/no_grad, or use the PyTorch module '
                'for training.')
        active = all_outputs[..., :end_idx, :]
        kc = self.manifold.k
        kc = float(kc.item()) if torch.is_tensor(kc) else float(kc)
        x = tangentattnres_forward_triton(active, self.weight.weight, self.weight.bias,
                                          k_curv=kc, max_norm=self.max_norm, eps=self.eps)
        # post block the kernel does not fuse (mirrors modeling.py:405-406)
        if self.manifold_out is not None:
            x = x * (self.manifold_out.k / self.manifold.k).sqrt()
        return x

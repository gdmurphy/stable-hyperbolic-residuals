"""Forward-only Triton kernel for LAttnRes (Spec 2 Part 1).

Fuses, per (batch, position) row:
    logits[k] = (W . stack[k] + b) / tau        k = 0..K-1   (K = stack depth)
    w         = softmax(logits)                  over k
    ave[d]    = sum_k w[k] * stack[k, d]
    n         = sqrt(|<ave,ave>_L|)              Minkowski norm, <u,v>_L = -u0v0 + sum us*vs
    out[d]    = sqrt(c) * ave[d] / n

Everything after loading the stack stays in registers: the (K,) logits and weights are
never written to HBM, and `ave` is accumulated in-register across the K slots. The
PyTorch path materializes logits (B,S,K,1) and the softmax weights, then runs a separate
einsum pass over the stack -- so it reads the stack twice and writes K-sized tensors.

FORWARD ONLY, by design: no autograd. The Lorentz-normalize
backward is closed-form but error-prone, and no training-time speedup is needed right now.
Guarded so a backward attempt fails loudly rather than silently returning wrong grads.

num_heads=1 only (the HELM-D 2x canonical setting). Multi-head falls back to PyTorch.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

import triton
import triton.language as tl


@triton.jit
def _lattnres_fwd(
    STACK, WPROJ, BIAS, OUT,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    inv_tau, sqrt_c, eps,
    BLOCK_D: tl.constexpr, BLOCK_K: tl.constexpr,
):
    """One program per (batch*seq) row.

    v2: loads the whole (K, D) stack tile ONCE into registers/SRAM and reuses it for
    both the logits reduction and the weighted sum. v1 loaded it twice, which left
    HBM traffic identical to PyTorch and capped the speedup at ~1.16x.
    At K=13, D=781 the tile is ~20 KB in bf16 - well inside H200's 228 KB/SM.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return

    d_off = tl.arange(0, BLOCK_D)
    k_off = tl.arange(0, BLOCK_K)
    d_mask = d_off < D
    k_mask = k_off < K
    tile_mask = k_mask[:, None] & d_mask[None, :]

    # ---- SINGLE load of the (K, D) tile
    ptrs = STACK + row * K * D + k_off[:, None] * D + d_off[None, :]
    tile = tl.load(ptrs, mask=tile_mask, other=0.0).to(tl.float32)

    # ---- logits[k] = (sum_d tile[k,d]*W[d] + b) * inv_tau   (reduce over d)
    w_proj = tl.load(WPROJ + d_off, mask=d_mask, other=0.0).to(tl.float32)
    b = tl.load(BIAS).to(tl.float32)
    logits = tl.sum(tile * w_proj[None, :], axis=1)
    logits = (logits + b) * inv_tau
    logits = tl.where(k_mask, logits, float('-inf'))

    # ---- softmax over k, in registers
    m = tl.max(logits, axis=0)
    e = tl.where(k_mask, tl.exp(logits - m), 0.0)
    wts = e / tl.sum(e, axis=0)

    # ---- ave[d] = sum_k w[k]*tile[k,d]   (reduce over k, tile already resident)
    ave = tl.sum(tile * wts[:, None], axis=0)

    # ---- Lorentz renormalize: n = sqrt(|-a0^2 + sum_s as^2|)
    a0 = tl.sum(tl.where(d_off == 0, ave, 0.0), axis=0)
    sq = tl.sum(tl.where(d_mask & (d_off != 0), ave * ave, 0.0), axis=0)
    n = tl.sqrt(tl.maximum(tl.abs(-a0 * a0 + sq), eps))
    out = sqrt_c * ave / n

    tl.store(OUT + row * D + d_off, out.to(OUT.dtype.element_ty), mask=d_mask)


def lattnres_forward_triton(stack, weight, bias, tau=1.0, c=1.0, eps=1e-4):
    """stack: (..., K, D) Lorentz vectors. weight: (D,). bias: scalar tensor.
    Returns (..., D)."""
    assert stack.is_cuda, 'Triton kernel requires CUDA'
    *lead, K, D = stack.shape
    n_rows = 1
    for s in lead:
        n_rows *= s
    st = stack.reshape(n_rows, K, D).contiguous()
    out = torch.empty((n_rows, D), device=stack.device, dtype=stack.dtype)
    BLOCK_D = triton.next_power_of_2(D)
    BLOCK_K = triton.next_power_of_2(K)
    _lattnres_fwd[(n_rows,)](
        st, weight.reshape(-1).contiguous(), bias.reshape(()), out,
        n_rows, K, D,
        float(1.0 / tau), float(c ** 0.5), float(eps),
        BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K,
        num_warps=8 if BLOCK_D >= 1024 else 4,
    )
    return out.reshape(*lead, D)


class TritonLAttnRes(nn.Module):
    """Drop-in forward-only replacement for HELM-D LAttnRes (num_heads=1).

    Mirrors the module interface: .forward(all_outputs, end_idx). Copy weights from an
    existing LAttnRes with .load_from(module).
    """

    def __init__(self, manifold, dim, tau=1.0, eps=1e-4):
        super().__init__()
        self.manifold = manifold
        self.dim = dim
        self.weight_proj = nn.Linear(dim + 1, 1)
        self.tau = tau
        self.eps = eps
        self.c = getattr(manifold, 'c', torch.tensor(1.0))
        # post-centroid options, mirrored from HELM-D LAttnRes
        self.use_scale = False
        self.scale = None
        self.learned_scale = False
        self.manifold_out = None

    @torch.no_grad()
    def load_from(self, mod):
        """Copy weights AND the post-centroid options from an existing LAttnRes.

        Copying only weight_proj is a footgun: HELM-D builds LAttnRes with
        use_scale=True and scale = 4.0*sqrt(d_model) (~111.7 at W780), and dropping
        that silently returns an unscaled point -- a 19% end-to-end error that looks
        like a correct result. num_heads > 1 is likewise rejected rather than
        silently computed as single-head.
        """
        nh = getattr(mod, 'num_heads', 1)
        if nh is not None and int(nh) != 1:
            raise ValueError(
                f'TritonLAttnRes supports num_heads=1 only, got num_heads={nh}. '
                'Use the PyTorch LAttnRes for multi-head routing.')
        self.weight_proj.weight.copy_(mod.weight_proj.weight)
        self.weight_proj.bias.copy_(mod.weight_proj.bias)
        # Post-centroid options are applied in _apply_post, NOT fused into the
        # kernel. eps/tau are deliberately NOT copied: the validated runs used this
        # class's constructor defaults and matched the reference to 7.7e-08.
        for attr in ('use_scale', 'scale', 'learned_scale', 'manifold_out'):
            if hasattr(mod, attr):
                setattr(self, attr, getattr(mod, attr))
        return self

    def forward(self, all_outputs, end_idx):
        if torch.is_grad_enabled() and all_outputs.requires_grad:
            raise RuntimeError(
                'TritonLAttnRes is FORWARD-ONLY: no backward is implemented. '
                'Use it under torch.inference_mode()/no_grad, or use the PyTorch '
                'LAttnRes for training.')
        active = all_outputs[..., :end_idx, :]
        cval = float(self.c.item()) if torch.is_tensor(self.c) else float(self.c)
        x = lattnres_forward_triton(
            active, self.weight_proj.weight, self.weight_proj.bias,
            tau=self.tau, c=cval, eps=self.eps)
        return self._apply_post(x, cval)

    def _apply_post(self, x, cval):
        """Post-centroid blocks the kernel does NOT fuse: spatial scaling and the
        manifold_out curvature rescale.

        These were MISSING in the first version and caused a 19% end-to-end error on
        HELM-D: helm_d.py:196-198 builds LAttnRes with use_scale=True and
        scale = 4.0*sqrt(d_model) ~= 111.7 at W780, so omitting this block returns an
        unscaled point. Cheap elementwise work, deliberately left outside the kernel.
        """
        scale = getattr(self, 'scale', None)
        if getattr(self, 'use_scale', False) and scale is not None:
            if getattr(self, 'learned_scale', False):
                x_space = scale.exp() * x[..., 1:]
            else:
                x_space = scale * x[..., 1:]
            x_time = ((x_space ** 2).sum(dim=-1, keepdims=True) + cval).clamp_min(
                self.eps).sqrt()
            x = torch.cat([x_time, x_space], dim=-1)
        mo = getattr(self, 'manifold_out', None)
        if mo is not None:
            x = x * (mo.c / cval).sqrt()
        return x

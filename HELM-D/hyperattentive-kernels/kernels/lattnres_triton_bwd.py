"""LAttnRes forward AND backward Triton kernels (Track 3).

Reference (`conv_util_layers.py::LAttnRes.forward`, num_heads=1 path):

    logits = weight_proj(active) / tau
    w      = softmax(logits, dim=-2)
    ave    = einsum('...lh,...ld->...hd', w, active)
    denom  = (-l_inner(ave, ave)).abs().clamp_min(eps).sqrt()
    x      = c.sqrt() * ave / denom
    [use_scale block]            -- plain torch in the wrapper, autograd handles it
    [manifold_out rescale]       -- likewise

This is the Lorentzian centroid, and it is where the large-radius cancellation
actually bites: `-l_inner(ave,ave) = ave_0^2 - ||ave_s||^2` subtracts two
quantities that are individually O(r^2) while their difference is O(1). At
r ~ 1e2 in fp32 both exceed 7e6 and the subtraction retains no significant
digits. That is a property of the FORMULATION, not of this kernel -- the
forward-only kernel already disagrees with the PyTorch reference by 0.978 on
such inputs, and the two are equally (un)trustworthy there. Expect the
large-radius edge cases below to look worse than TangentAttnRes's, which is
immune because origin tangent vectors have zero time component.

Backward, with `dave = dL/dave`:

    q      = ave_0^2 - sum_{d>=1} ave_d^2          (before abs/clamp)
    s      = sign(q)                                (the abs() derivative)
    denom  = sqrt(max(|q|, eps))
    P      = sum_d g_d ave_d
    base   = sqrt(c) / denom
    coef   = sqrt(c) * P * s / denom^3              (0 when the eps clamp binds,
                                                     since denom is then constant)
    dave_0 = base*g_0 - coef*ave_0                  (note the SIGN FLIP at d=0:
    dave_j = base*g_j + coef*ave_j   (j>=1)          Minkowski, dq/dave_0 = +2ave_0
                                                     but dq/dave_j = -2ave_j)

then through the softmax-weighted sum, with c_k = dave . a_k and m = dave . ave:

    d_k          = w_k (c_k - m) / tau              (the /tau comes from the logits)
    grad_a_k     = w_k * dave + d_k * W
    grad_W       = sum_k d_k a_k
    grad_b       = sum_k d_k                        (== 0, softmax shift invariance)

Scope matches the forward-only kernel: num_heads=1 and a FIXED tau. Learnable
tau and layer_scale_route are rejected in `load_from` rather than silently
ignored -- the same footgun class as the dropped `use_scale` that the forward
kernel's guard already covers.
"""
import torch
import torch.nn as nn

import triton
import triton.language as tl


@triton.jit
def _lar_fwd(
    STACK, WPROJ, BIAS, OUT, WTS,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    inv_tau, sqrt_c, eps,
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

    logits = (tl.sum(tile * w_proj[None, :], axis=1) + b) * inv_tau
    logits = tl.where(k_mask, logits, float('-inf'))
    mx = tl.max(logits, axis=0)
    e = tl.where(k_mask, tl.exp(logits - mx), 0.0)
    wts = e / tl.sum(e, axis=0)

    ave = tl.sum(tile * wts[:, None], axis=0)

    a0 = tl.sum(tl.where(d_off == 0, ave, 0.0), axis=0)
    sp = tl.sum(tl.where(d_mask & (d_off != 0), ave * ave, 0.0), axis=0)
    q = a0 * a0 - sp
    denom = tl.sqrt(tl.maximum(tl.abs(q), eps))
    out = sqrt_c * ave / denom

    tl.store(OUT + row * D + d_off, out.to(OUT.dtype.element_ty), mask=d_mask)
    tl.store(WTS + row * K + k_off, wts.to(WTS.dtype.element_ty), mask=k_mask)


@triton.jit
def _lar_bwd(
    STACK, WPROJ, WTS, GOUT, GSTACK, DVEC,
    n_rows, K: tl.constexpr, D: tl.constexpr,
    inv_tau, sqrt_c, eps,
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

    ave = tl.sum(tile * wts[:, None], axis=0)

    a0 = tl.sum(tl.where(d_off == 0, ave, 0.0), axis=0)
    sp = tl.sum(tl.where(d_mask & (d_off != 0), ave * ave, 0.0), axis=0)
    q = a0 * a0 - sp
    qa = tl.abs(q)
    clamped = qa < eps
    denom = tl.sqrt(tl.maximum(qa, eps))
    sgn = tl.where(q >= 0.0, 1.0, -1.0)

    P = tl.sum(tl.where(d_mask, g * ave, 0.0), axis=0)
    base = sqrt_c / denom
    coef = tl.where(clamped, 0.0, sqrt_c * P * sgn / (denom * denom * denom))

    # Minkowski sign flip: dq/dave_0 = +2 ave_0, dq/dave_j = -2 ave_j
    dave = tl.where(d_off == 0, base * g - coef * ave, base * g + coef * ave)
    dave = tl.where(d_mask, dave, 0.0)

    c_k = tl.sum(tile * dave[None, :], axis=1)
    m = tl.sum(wts * c_k, axis=0)
    dlogit = tl.where(k_mask, wts * (c_k - m) * inv_tau, 0.0)

    gstack = wts[:, None] * dave[None, :] + dlogit[:, None] * w_proj[None, :]
    tl.store(GSTACK + row * K * D + k_off[:, None] * D + d_off[None, :],
             gstack.to(GSTACK.dtype.element_ty), mask=m2)
    tl.store(DVEC + row * K + k_off, dlogit.to(DVEC.dtype.element_ty), mask=k_mask)


class _LAttnResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, stack, weight, bias, tau, c, eps):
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
        _lar_fwd[(n_rows,)](
            st, w, b, out, wts, n_rows, K, D,
            float(1.0 / tau), float(c ** 0.5), float(eps),
            BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4,
        )
        ctx.save_for_backward(st, w, wts)
        ctx.cfg = (n_rows, K, D, float(1.0 / tau), float(c ** 0.5), float(eps),
                   BLOCK_D, BLOCK_K, fp64, tuple(lead))
        return out.reshape(*lead, D)

    @staticmethod
    def backward(ctx, gout):
        st, w, wts = ctx.saved_tensors
        (n_rows, K, D, inv_tau, sqrt_c, eps,
         BLOCK_D, BLOCK_K, fp64, lead) = ctx.cfg
        go = gout.reshape(n_rows, D).contiguous().to(st.dtype)
        gstack = torch.empty_like(st)
        dvec = torch.empty((n_rows, K), device=st.device, dtype=st.dtype)
        _lar_bwd[(n_rows,)](
            st, w, wts, go, gstack, dvec, n_rows, K, D,
            inv_tau, sqrt_c, eps,
            BLOCK_D=BLOCK_D, BLOCK_K=BLOCK_K, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4,
        )
        gw = torch.einsum('rk,rkd->d', dvec, st).reshape(1, D)
        gb = dvec.sum().reshape(1)
        return gstack.reshape(*lead, K, D), gw, gb, None, None, None


def lattnres_triton(stack, weight, bias, tau=1.0, c=1.0, eps=1e-4):
    return _LAttnResFn.apply(stack, weight, bias, tau, c, eps)


class TritonLAttnResFull(nn.Module):
    """Drop-in for HELM-D LAttnRes (num_heads=1), forward AND backward.

    The `use_scale` and `manifold_out` post-processing is applied here with
    plain torch ops, so autograd differentiates it -- no need to fuse it, and
    no risk of silently dropping it (the bug the forward kernel's guard exists
    to prevent).
    """

    def __init__(self, manifold, dim, tau=1.0, eps=1e-4):
        super().__init__()
        self.manifold = manifold
        self.weight_proj = nn.Linear(dim + 1, 1)
        self.tau = tau
        self.eps = eps
        self.use_scale = False
        self.scale = None
        self.learned_scale = False
        self.manifold_out = None

    @torch.no_grad()
    def load_from(self, mod):
        nh = getattr(mod, 'num_heads', 1)
        if nh is not None and int(nh) != 1:
            raise ValueError(
                f'TritonLAttnResFull supports num_heads=1 only, got num_heads={nh}. '
                'Use the PyTorch LAttnRes for multi-head routing.')
        if getattr(mod, 'learnable_tau', False):
            raise ValueError(
                'TritonLAttnResFull supports a FIXED tau only; this module has '
                'learnable_tau=True, whose gradient the kernel does not compute. '
                'Use the PyTorch LAttnRes.')
        lsr = getattr(mod, 'layer_scale_route', 0.0)
        if lsr and float(lsr) > 0:
            raise ValueError(
                f'TritonLAttnResFull does not implement layer_scale_route '
                f'(got {lsr}), which biases the most-recent routing logit. '
                'Use the PyTorch LAttnRes.')
        self.weight_proj.weight.copy_(mod.weight_proj.weight)
        self.weight_proj.bias.copy_(mod.weight_proj.bias)
        for attr in ('use_scale', 'scale', 'learned_scale', 'manifold_out'):
            if hasattr(mod, attr):
                setattr(self, attr, getattr(mod, attr))
        return self

    def forward(self, all_outputs, end_idx):
        active = all_outputs[..., :end_idx, :]
        c = self.manifold.c
        cval = float(c.item()) if torch.is_tensor(c) else float(c)
        tau = self.tau
        tau = float(tau.item()) if torch.is_tensor(tau) else float(tau)
        x = lattnres_triton(active, self.weight_proj.weight,
                            self.weight_proj.bias, tau=tau, c=cval, eps=self.eps)
        if getattr(self, 'use_scale', False) and self.scale is not None:
            sc = self.scale.exp() if self.learned_scale else self.scale
            x_space = sc * x[..., 1:]
            x_time = ((x_space ** 2).sum(dim=-1, keepdim=True)
                      + cval).clamp_min(self.eps).sqrt()
            x = torch.cat([x_time, x_space], dim=-1)
        mo = getattr(self, 'manifold_out', None)
        if mo is not None:
            x = x * (mo.c / c).sqrt()
        return x

"""TangentResidual forward+backward Triton kernel, HELM `lmath` convention.

Companion to `tangentres_triton_bwd.py`, which targets the hyperbolic BERT's
`lmath`. The two conventions agree on-manifold and diverge off it, so they need
separate Jacobians; see LMATH_DIFF.md and KERNEL_DERIVATION.md.

Reference: `helm/hypercore/nn/conv/conv_util_layers.py::TangentResidual`

    vx  = lmath.logmap0(x, k=c, is_tan_normalize=False)
    vy  = lmath.logmap0(y, k=c, is_tan_normalize=False)
    out = lmath.expmap0(vx + vy, k=c)

HELM's maps, unrolled from source:

    logmap0(y) = Acosh(y0/sk) * [0, y_s] / ||y_s||          (time is EXACTLY 0)

    Acosh(a) = log(x + z),  x = max(a, 1+1e-8),  z = sqrt(max(x^2-1, 1e-9))
    ||w||    = sqrt(max(<w,w>_L, 1e-9))     (LeakyClamp: gradient x1e-8 below floor)

`Acosh` and `||.||` are HELM's `manifolds/utils.py` versions, not the true
functions; the kernel reproduces them exactly, including the per-dtype floor
(in float32, torch casts `1+1e-8` to 1.0, so Acosh(1) = log(1+sqrt(1e-9)) ~ 3.2e-5).
    expmap0(u) : n_c = min(||u||, 50),  d = n_c/sk
                 out = [ sk*cosh(d) + sk*sinh(d)*u0/n_c,  sk*sinh(d)*u_s/n_c ]

Note HELM clamps the tangent norm at 50 (not the BERT's 10), applies the clamp
BEFORE dividing, and keeps the computed time component rather than recomputing
it with `_project`.

Jacobians (A = sum_{j>=1} g_j v_j):

    logmap0:  du_j = (ac/nrm)*g_j - L*ac*A*y_s_j/nrm^3      (j >= 1)
              du_0 = A / (sk * z * nrm)
    expmap0:  du_j = sk*sh*g_j/n + L*u_j*[g0*sh/n + ch*A/n^2 - sk*sh*A/n^3]
              (the n^2 and n^3 denominators are evaluated as repeated division
               by n, never as a cube: n^3 overflows fp32 at n ~ 7e12 and the
               residual stream passes through that range during training)

    L = 1 when the squared norm is >= 1e-9, else 1e-8 (LeakyClamp backward).
    The Acosh clamp runs under no_grad, so its derivative carries no L.
              du_0 = g0 * sk*sh/n                    (NOT zero -- see below)
              (outside the clamp, n -> 50 and the bracket vanishes)

`du_0` of expmap0 is nonzero even though the input's time component is zero:
the output's time is `l_v + r_v_0` and `d(r_v_0)/d(u_0) = sk*sinh(d)/n_c`
independently of `u_0`'s value. A derivation that drops it reproduces the space
gradient exactly and the full vector to only ~0.36 relative.

Part of the hyperattentive-kernels project. MIT licensed; see LICENSE.
"""
import math

import torch
import torch.nn as nn

import triton
import triton.language as tl
from triton.language.extra import libdevice

# HELM's numerical floors, mirrored so the kernel matches the reference at the
# boundaries: utils.sqrt clamps its argument at 1e-9, utils.acosh clamps its
# argument at 1 + eps with eps = 1e-8.
SQRT_ARG_MIN = 1e-9
ACOSH_ARG_MIN = 1.0 + 1e-8
EXPMAP_NORM_MAX = 50.0


@triton.jit
def _floors(like):
    """Dtype-exact floor constants, matching HELM's per-dtype clamp behaviour.

    A bare float literal or a Python float argument is materialised by Triton as
    float32. That silently changes HELM's floors in the FP64 path: `1 + 1e-8`
    rounds to exactly 1.0 and `1e-9` loses ~3e-8 relative. So every constant is
    built from `like` (a tensor in the working dtype) using divisors that are
    exact in float32 (1e8 = 2^8*5^8 and 1e9 = 2^9*5^9 fit in 24 bits):

      fp64 branch: sqrt floor 1e-9, acosh floor 1.00000001    (as torch float64)
      fp32 branch: sqrt floor f32(1e-9), acosh floor 1.0       (as torch float32,
                   whose clamp casts `min=1+1e-8` to float32, i.e. to 1.0)
    """
    one = like * 0.0 + 1.0
    sqrt_floor = one / 1000000000.0
    acosh_floor = one + one / 100000000.0
    leak = one / 100000000.0          # utils.LeakyClamp backward scale (eps=1e-8)
    return sqrt_floor, acosh_floor, leak


@triton.jit
def _hacosh(a, sqrt_floor, acosh_floor):
    """HELM's `utils.Acosh`, not true acosh.

    forward : x = max(a, 1+eps);  z = sqrt(max(x*x - 1, 1e-9));  log(x + z)
    backward: grad / z            (the clamp runs under no_grad, so no leak)

    Identical to acosh wherever x*x - 1 >= 1e-9; differs only at the floor,
    which is exactly where the near-origin gates were failing.
    """
    x = tl.maximum(a, acosh_floor)
    # `tl.maximum(x*x, 0)` is an identity on a square, but it forces the product
    # to be ROUNDED before the subtraction. Written as `x*x - 1.0` the compiler
    # contracts the pair into an FMA, which keeps a digit torch discards. At the
    # floor `x*x - 1` is catastrophically cancelled (x = 1+1e-8, so the result is
    # ~2e-8 out of operands of size 1), and that one digit is a 2.5e-9 relative
    # difference in z -- and hence in the 1/z gradient. Reproducing torch's
    # rounding is the difference between matching the reference to 1e-16 and to
    # only 2.5e-9 near the origin.
    xx = tl.maximum(x * x, 0.0)
    z = tl.sqrt(tl.maximum(xx - 1.0, sqrt_floor))
    return libdevice.log(x + z), z


@triton.jit
def _hlogmap0(y0, ys, d_mask, d_off, sk, sqrt_floor, acosh_floor):
    """HELM logmap0 on one row. Returns (space part, acosh value, z, ||y_s||, ||y_s||^2).

    The time component of the result is identically zero.
    """
    sum_sq = tl.sum(tl.where(d_mask & (d_off != 0), ys * ys, 0.0), axis=0)
    nrm = tl.sqrt(tl.maximum(sum_sq, sqrt_floor))
    ac, z = _hacosh(y0 / sk, sqrt_floor, acosh_floor)
    return tl.where(d_off != 0, ac * ys / nrm, 0.0), ac, z, nrm, sum_sq


@triton.jit
def _tangentres_helm_fwd(
    X, Y, OUT,
    n_rows, D: tl.constexpr,
    sk, max_norm,
    BLOCK_D: tl.constexpr, FP64: tl.constexpr,
):
    """Fused forward: expmap0(logmap0(x) + logmap0(y)), HELM convention.

    Grid (n_rows,), one program per (batch, position) row. Both operands are
    loaded once into a BLOCK_D-wide tile (next_power_of_2 of D, masked at the
    edge) and every intermediate stays in registers.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return
    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < D

    if FP64:
        x = tl.load(X + row * D + d_off, mask=d_mask, other=0.0).to(tl.float64)
        y = tl.load(Y + row * D + d_off, mask=d_mask, other=0.0).to(tl.float64)
    else:
        x = tl.load(X + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        y = tl.load(Y + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)

    x0 = tl.sum(tl.where(d_off == 0, x, 0.0), axis=0)
    y0 = tl.sum(tl.where(d_off == 0, y, 0.0), axis=0)
    sqrt_floor, acosh_floor, leak = _floors(x0)
    vx, _, _, _, _ = _hlogmap0(x0, x, d_mask, d_off, sk, sqrt_floor, acosh_floor)
    vy, _, _, _, _ = _hlogmap0(y0, y, d_mask, d_off, sk, sqrt_floor, acosh_floor)
    v = vx + vy                                     # time component exactly 0

    n = tl.sqrt(tl.maximum(tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0),
                                  axis=0), sqrt_floor))
    n_c = tl.minimum(n, max_norm)
    d = n_c / sk
    out_s = sk * libdevice.sinh(d) * v / n_c
    t = sk * libdevice.cosh(d)
    out = tl.where(d_off == 0, t, out_s)
    tl.store(OUT + row * D + d_off, out.to(OUT.dtype.element_ty), mask=d_mask)


@triton.jit
def _tangentres_helm_bwd(
    X, Y, GOUT, GX, GY,
    n_rows, D: tl.constexpr,
    sk, max_norm,
    BLOCK_D: tl.constexpr, FP64: tl.constexpr,
):
    """Fused backward, HELM convention.

    Recomputes the two tangent images rather than storing them: the operands
    must be re-read for the input gradients anyway.

    Correctness invariants:
      * `utils.sqrt` clamps via LeakyClamp, which IS in the autograd graph for
        `_norm`: when the squared norm is below 1e-9, the derivative through the
        norm is scaled by 1e-8 rather than passed through. Both the logmap0
        denominator and the expmap0 norm carry this `leak` factor.
      * `utils.Acosh` backward is grad/z with z floored, and its clamp runs under
        no_grad, so the acosh derivative is NOT leaked.
      * Outside the tangent-norm clamp at 50 only the direct term survives.
    """
    row = tl.program_id(0)
    if row >= n_rows:
        return
    d_off = tl.arange(0, BLOCK_D)
    d_mask = d_off < D

    if FP64:
        x = tl.load(X + row * D + d_off, mask=d_mask, other=0.0).to(tl.float64)
        y = tl.load(Y + row * D + d_off, mask=d_mask, other=0.0).to(tl.float64)
        g = tl.load(GOUT + row * D + d_off, mask=d_mask, other=0.0).to(tl.float64)
    else:
        x = tl.load(X + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        y = tl.load(Y + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)
        g = tl.load(GOUT + row * D + d_off, mask=d_mask, other=0.0).to(tl.float32)

    x0 = tl.sum(tl.where(d_off == 0, x, 0.0), axis=0)
    y0 = tl.sum(tl.where(d_off == 0, y, 0.0), axis=0)
    sqrt_floor, acosh_floor, leak = _floors(x0)
    vx, ac_x, z_x, nx, sx = _hlogmap0(x0, x, d_mask, d_off, sk, sqrt_floor, acosh_floor)
    vy, ac_y, z_y, ny, sy = _hlogmap0(y0, y, d_mask, d_off, sk, sqrt_floor, acosh_floor)
    v = vx + vy

    # ---- expmap0 backward: g -> du
    sum_v = tl.sum(tl.where(d_mask & (d_off != 0), v * v, 0.0), axis=0)
    n = tl.sqrt(tl.maximum(sum_v, sqrt_floor))
    leak_v = tl.where(sum_v >= sqrt_floor, 1.0, leak)
    inside = n <= max_norm
    n_c = tl.minimum(n, max_norm)
    d = n_c / sk
    sh = libdevice.sinh(d)
    ch = libdevice.cosh(d)
    g0 = tl.sum(tl.where(d_off == 0, g, 0.0), axis=0)
    A = tl.sum(tl.where(d_mask & (d_off != 0), g * v, 0.0), axis=0)

    # Scale down BEFORE multiplying up. Written as A/(n*n*n) the denominator
    # overflows fp32 at n > (3.4e38)^(1/3) ~ 7e12, which the residual stream
    # reaches transiently early in training (measured: |t| 1.5e13 by step 4).
    # The reference never forms the cube -- autograd differentiates through
    # separate divisions -- so this is an artefact of the algebra, not of HELM.
    A_n = A / n
    bracket = g0 * sh / n + (ch * A_n) / n - ((sk * sh * A_n) / n) / n
    du_in = sk * sh * g / n + leak_v * v * bracket
    du_out = sk * sh * g / max_norm
    du_s = tl.where(inside, du_in, du_out)
    du_0 = g0 * sk * sh / tl.where(inside, n, max_norm)
    du = tl.where(d_mask, tl.where(d_off == 0, du_0, du_s), 0.0)

    # ---- logmap0 backward, once per operand
    leak_x = tl.where(sx >= sqrt_floor, 1.0, leak)
    leak_y = tl.where(sy >= sqrt_floor, 1.0, leak)
    Ax = tl.sum(tl.where(d_mask & (d_off != 0), du * x, 0.0), axis=0)
    Ay = tl.sum(tl.where(d_mask & (d_off != 0), du * y, 0.0), axis=0)

    # Same restructuring: (Ax/nx) * (x/nx) / nx instead of Ax*x/nx^3.
    Ax_n = Ax / nx
    Ay_n = Ay / ny
    gx_s = (ac_x / nx) * du - leak_x * ac_x * Ax_n * (x / nx) / nx
    gy_s = (ac_y / ny) * du - leak_y * ac_y * Ay_n * (y / ny) / ny
    gx_0 = Ax / (sk * z_x * nx)
    gy_0 = Ay / (sk * z_y * ny)

    gx = tl.where(d_mask, tl.where(d_off == 0, gx_0, gx_s), 0.0)
    gy = tl.where(d_mask, tl.where(d_off == 0, gy_0, gy_s), 0.0)
    tl.store(GX + row * D + d_off, gx.to(GX.dtype.element_ty), mask=d_mask)
    tl.store(GY + row * D + d_off, gy.to(GY.dtype.element_ty), mask=d_mask)


def _check_inputs(*tensors):
    """Validate device, shape and dtype agreement before launching."""
    ref = tensors[0]
    if not ref.is_cuda:
        raise RuntimeError('Triton kernels require CUDA tensors; got '
                           f'{ref.device}. Use the PyTorch reference on CPU.')
    for t in tensors[1:]:
        if t.device != ref.device:
            raise ValueError(f'device mismatch: {ref.device} vs {t.device}')
        if t.dtype != ref.dtype:
            raise ValueError(f'dtype mismatch: {ref.dtype} vs {t.dtype}')


class _TangentResHelmFn(torch.autograd.Function):
    """autograd.Function for the HELM-convention pairwise tangent residual."""

    @staticmethod
    def forward(ctx, x, y, c, max_norm):
        _check_inputs(x, y)
        if x.shape != y.shape:
            raise ValueError(f'shape mismatch: {tuple(x.shape)} vs {tuple(y.shape)}')
        *lead, D = x.shape
        n_rows = 1
        for s in lead:
            n_rows *= s
        xf = x.reshape(n_rows, D).contiguous()
        yf = y.reshape(n_rows, D).contiguous()
        out = torch.empty_like(xf)
        BLOCK_D = triton.next_power_of_2(D)
        fp64 = xf.dtype == torch.float64
        sk = float(math.sqrt(c))
        _tangentres_helm_fwd[(n_rows,)](
            xf, yf, out, n_rows, D, sk, max_norm,
            BLOCK_D=BLOCK_D, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4)
        ctx.save_for_backward(xf, yf)
        ctx.cfg = (n_rows, D, sk, max_norm, BLOCK_D, fp64, tuple(lead))
        return out.reshape(*lead, D)

    @staticmethod
    def backward(ctx, grad_output):
        xf, yf = ctx.saved_tensors
        n_rows, D, sk, max_norm, BLOCK_D, fp64, lead = ctx.cfg
        go = grad_output.reshape(n_rows, D).contiguous().to(xf.dtype)
        gx = torch.empty_like(xf)
        gy = torch.empty_like(yf)
        _tangentres_helm_bwd[(n_rows,)](
            xf, yf, go, gx, gy, n_rows, D, sk, max_norm,
            BLOCK_D=BLOCK_D, FP64=fp64,
            num_warps=8 if BLOCK_D >= 1024 else 4)
        return (gx.reshape(*lead, D), gy.reshape(*lead, D),
                None, None)


def tangentres_helm_triton(x, y, c=1.0, max_norm=EXPMAP_NORM_MAX):
    """Functional entry point, HELM `lmath` convention.

    Args:
        x, y: (..., D) Lorentz points.
        c:    manifold curvature (HELM names it `c`; the BERT names it `k`).

    Returns:
        (..., D) Lorentz points, expmap0(logmap0(x) + logmap0(y)).

    The floors (1e-9 under sqrt, 1+1e-8 under acosh) are not arguments: they are
    rebuilt inside the kernel in the working dtype, because a Python float passed
    to a Triton kernel is typed float32 and would change them in the FP64 path.
    """
    return _TangentResHelmFn.apply(x, y, c, max_norm)


class TritonTangentResidualHelm(nn.Module):
    """Drop-in for HELM's `TangentResidual` (parameter-free form).

    The reference also supports a learnable `w_y` and an optional
    `manifold_out` rescale. Both are rejected rather than silently ignored --
    the same footgun as the dropped `use_scale` in the LAttnRes kernel.
    """

    def __init__(self, manifold, manifold_out=None):
        super().__init__()
        self.manifold = manifold
        self.manifold_out = manifold_out

    @torch.no_grad()
    def load_from(self, mod):
        if getattr(mod, 'w_y', None) is not None:
            raise ValueError(
                'TritonTangentResidualHelm implements the parameter-free form '
                'only; this module has a learnable w_y, whose gradient the '
                'kernel does not compute. Use the PyTorch TangentResidual.')
        self.manifold = mod.manifold
        self.manifold_out = getattr(mod, 'manifold_out', None)
        return self

    def forward(self, x, y):
        c = self.manifold.c
        c = float(c.item()) if torch.is_tensor(c) else float(c)
        out = tangentres_helm_triton(x, y, c=c)
        if self.manifold_out is not None:
            out = out * (self.manifold_out.c / self.manifold.c).sqrt()
        return out

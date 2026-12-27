"""Forward + backward Triton kernels for TangentResidual (Track 1).

Reference (verbatim semantics, read from the source -- NOT from the spec sketch):

    TangentResidual.forward(x, y) = expmap0(logmap0(x) + logmap0(y))

    _inner0(v, k)  = -v[0]
    _logmap0(y, k) = acosh(alpha.clamp_min(1+1e-8)) / sqrt(alpha^2 - 1)
                     * (y - alpha * e0),     alpha = -_inner0(y,k) = y[0]
    _expmap0(u, k): n = _norm(u); u = u/n; n = n.clamp_max(10.)
                    r_v = sinh(n) * u ; then _project recomputes the time
                    component as sqrt(k + ||r_v_space||^2).

IMPORTANT -- the spec's Track 1 derivation assumed logmap0 was
`arcsinh(||s||) * s/||s||`. That is equal to the above ON the manifold, but it
is NOT the same function off the manifold: the reference routes through the TIME
component via `alpha = y[0]`, so d(logmap0)/d(y[0]) is NONZERO. autograd.gradcheck
perturbs y[0] freely, so a Jacobian built on the arcsinh form fails gradcheck even
though the forward matches. The Jacobian below follows the reference.

Because (y - alpha*e0) zeroes the time component exactly, write

    c(a) = acosh(max(a, 1+1e-8)) / sqrt(a^2 - 1)
    logmap0(x) = (0, c(ax) * x_s)          ax = x[0], x_s = x[1:]

FORWARD
    u   = c(ax)*x_s + c(ay)*y_s            (tangent, time component 0)
    n   = ||u||                            (Minkowski norm of a pure-space
                                            vector == Euclidean norm)
    f   = sinh(min(n,10)) / n
    o_s = f * u
    o_t = sqrt(k + ||o_s||^2)

BACKWARD  (g = (g_t, g_s) is the incoming gradient)
    G_i      = g_s_i + g_t * o_s_i / o_t
    f'       = (n*cosh(n) - sinh(n)) / n^2      for n < 10
             = -sinh(10) / n^2                  for n >= 10
    dL/du_j  = f*G_j + f' * (G . u) * u_j / n
    dL/dx_s  = c(ax) * dL/du
    dL/dax   = c'(ax) * (dL/du . x_s)
    c'(a)    = (1 - a*c(a)) / (a^2 - 1)         for a > 1+1e-8
             = -acosh(1+1e-8) * a / (a^2-1)^{3/2}   in the clamped regime
    (and symmetrically for y)

CLAMP REGIMES (both produce genuine gradient discontinuities; documented, not hidden)
  * alpha <= 1+1e-8  -- points at/near the origin. acosh's argument is clamped so
    the numerator stops responding to alpha. Near-origin gradcheck is expected to
    be delicate here; the benchmark tests it explicitly.
  * n >= 10 -- expmap0's tangent-norm clamp. f' changes branch.

FORWARD+BACKWARD. Training-capable, unlike the forward-only kernels.
"""
import torch
import torch.nn as nn

import triton
import triton.language as tl
from triton.language.extra import libdevice

ACOSH_CLAMP = 1.0 + 1e-8
MAX_TAN_NORM = 10.0


@triton.jit
def _c_of_alpha(a, eps):
    """c(a) = acosh(max(a, 1+1e-8)) / sqrt(a^2 - 1), matching the reference."""
    a_cl = tl.maximum(a, 1.0 + 1e-8)
    num = libdevice.acosh(a_cl)
    den = tl.sqrt(tl.maximum(a * a - 1.0, eps))
    return num / den


@triton.jit
def _tangentres_fwd(X, Y, OUT, n_rows, D: tl.constexpr,
                    k_curv, eps, BLOCK_D: tl.constexpr,
                    FP64: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    d = tl.arange(0, BLOCK_D)
    m = d < D
    m_s = m & (d != 0)

    if FP64:
        x = tl.load(X + row * D + d, mask=m, other=0.0).to(tl.float64)
        y = tl.load(Y + row * D + d, mask=m, other=0.0).to(tl.float64)
    else:
        x = tl.load(X + row * D + d, mask=m, other=0.0).to(tl.float32)
        y = tl.load(Y + row * D + d, mask=m, other=0.0).to(tl.float32)

    ax = tl.sum(tl.where(d == 0, x, 0.0), axis=0)
    ay = tl.sum(tl.where(d == 0, y, 0.0), axis=0)
    cx = _c_of_alpha(ax, eps)
    cy = _c_of_alpha(ay, eps)

    # tangent sum: space components only (time is exactly 0 by construction)
    u = tl.where(m_s, cx * x + cy * y, 0.0)
    n = tl.sqrt(tl.maximum(tl.sum(u * u, axis=0), eps))
    n_c = tl.minimum(n, 10.0)
    f = libdevice.sinh(n_c) / n

    o_s = tl.where(m_s, f * u, 0.0)
    o_t = tl.sqrt(k_curv + tl.sum(o_s * o_s, axis=0))
    out = tl.where(d == 0, o_t, o_s)
    tl.store(OUT + row * D + d, out.to(OUT.dtype.element_ty), mask=m)


@triton.jit
def _tangentres_bwd(X, Y, GOUT, GX, GY, n_rows, D: tl.constexpr,
                    k_curv, eps, BLOCK_D: tl.constexpr,
                    FP64: tl.constexpr):
    row = tl.program_id(0)
    if row >= n_rows:
        return
    d = tl.arange(0, BLOCK_D)
    m = d < D
    m_s = m & (d != 0)

    if FP64:
        x = tl.load(X + row * D + d, mask=m, other=0.0).to(tl.float64)
        y = tl.load(Y + row * D + d, mask=m, other=0.0).to(tl.float64)
        g = tl.load(GOUT + row * D + d, mask=m, other=0.0).to(tl.float64)
    else:
        x = tl.load(X + row * D + d, mask=m, other=0.0).to(tl.float32)
        y = tl.load(Y + row * D + d, mask=m, other=0.0).to(tl.float32)
        g = tl.load(GOUT + row * D + d, mask=m, other=0.0).to(tl.float32)

    # ---- recompute forward (cheaper than staging intermediates to HBM)
    ax = tl.sum(tl.where(d == 0, x, 0.0), axis=0)
    ay = tl.sum(tl.where(d == 0, y, 0.0), axis=0)
    cx = _c_of_alpha(ax, eps)
    cy = _c_of_alpha(ay, eps)
    u = tl.where(m_s, cx * x + cy * y, 0.0)
    n = tl.sqrt(tl.maximum(tl.sum(u * u, axis=0), eps))
    n_c = tl.minimum(n, 10.0)
    sh = libdevice.sinh(n_c)
    f = sh / n
    o_s = tl.where(m_s, f * u, 0.0)
    o_t = tl.sqrt(k_curv + tl.sum(o_s * o_s, axis=0))

    # ---- fold the time-component gradient into the space gradient
    g_t = tl.sum(tl.where(d == 0, g, 0.0), axis=0)
    g_s = tl.where(m_s, g, 0.0)
    G = tl.where(m_s, g_s + g_t * o_s / o_t, 0.0)

    # ---- d/du through expmap0.  branch on the tangent-norm clamp
    fp = tl.where(n < 10.0,
                  (n * libdevice.cosh(n_c) - sh) / (n * n),
                  -sh / (n * n))
    Gdotu = tl.sum(G * u, axis=0)
    du = tl.where(m_s, f * G + fp * Gdotu * u / n, 0.0)

    # ---- d/dx, d/dy through logmap0
    in_clamp_x = ax <= (1.0 + 1e-8)
    in_clamp_y = ay <= (1.0 + 1e-8)
    dx2m1 = tl.maximum(ax * ax - 1.0, eps)
    dy2m1 = tl.maximum(ay * ay - 1.0, eps)
    acl = libdevice.acosh(1.0 + 1e-8)
    cpx = tl.where(in_clamp_x, -acl * ax / (dx2m1 * tl.sqrt(dx2m1)),
                   (1.0 - ax * cx) / dx2m1)
    cpy = tl.where(in_clamp_y, -acl * ay / (dy2m1 * tl.sqrt(dy2m1)),
                   (1.0 - ay * cy) / dy2m1)

    du_dot_xs = tl.sum(tl.where(m_s, du * x, 0.0), axis=0)
    du_dot_ys = tl.sum(tl.where(m_s, du * y, 0.0), axis=0)

    gx = tl.where(d == 0, cpx * du_dot_xs, cx * du)
    gy = tl.where(d == 0, cpy * du_dot_ys, cy * du)
    tl.store(GX + row * D + d, gx.to(GX.dtype.element_ty), mask=m)
    tl.store(GY + row * D + d, gy.to(GY.dtype.element_ty), mask=m)


def _launch(fn, n_rows, D, *args):
    BLOCK_D = triton.next_power_of_2(D)
    fn[(n_rows,)](*args, n_rows, D, BLOCK_D=BLOCK_D,
                  num_warps=8 if BLOCK_D >= 1024 else 4)


class _TangentResFn(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, y, k_curv, eps):
        assert x.is_cuda and x.shape == y.shape
        lead, D = x.shape[:-1], x.shape[-1]
        n_rows = 1
        for s in lead:
            n_rows *= s
        xc = x.reshape(n_rows, D).contiguous()
        yc = y.reshape(n_rows, D).contiguous()
        out = torch.empty_like(xc)
        BLOCK_D = triton.next_power_of_2(D)
        _tangentres_fwd[(n_rows,)](xc, yc, out, n_rows, D, float(k_curv),
                                   float(eps), BLOCK_D=BLOCK_D,
                                   FP64=(x.dtype == torch.float64),
                                   num_warps=8 if BLOCK_D >= 1024 else 4)
        ctx.save_for_backward(xc, yc)
        ctx.k_curv, ctx.eps, ctx.lead, ctx.D = float(k_curv), float(eps), lead, D
        return out.reshape(*lead, D)

    @staticmethod
    def backward(ctx, grad_out):
        xc, yc = ctx.saved_tensors
        n_rows, D = xc.shape
        go = grad_out.reshape(n_rows, D).contiguous()
        gx = torch.empty_like(xc)
        gy = torch.empty_like(yc)
        BLOCK_D = triton.next_power_of_2(D)
        _tangentres_bwd[(n_rows,)](xc, yc, go, gx, gy, n_rows, D,
                                   ctx.k_curv, ctx.eps, BLOCK_D=BLOCK_D,
                                   FP64=(xc.dtype == torch.float64),
                                   num_warps=8 if BLOCK_D >= 1024 else 4)
        return (gx.reshape(*ctx.lead, D), gy.reshape(*ctx.lead, D), None, None)


def tangentres_triton(x, y, k_curv=1.0, eps=1e-8):
    return _TangentResFn.apply(x, y, k_curv, eps)


class TritonTangentResidual(nn.Module):
    """Drop-in for TangentResidual, forward AND backward.

    Unlike the forward-only kernels this one is training-capable: no grad guard.
    TangentResidual is parameter-free, so there are no weights to carry -- but the
    manifold's curvature is read from the module, mirroring the reference.
    """

    def __init__(self, manifold, eps=1e-8):
        super().__init__()
        self.manifold = manifold
        self.eps = eps

    def forward(self, x, y):
        k = self.manifold.k
        k = float(k.item()) if torch.is_tensor(k) else float(k)
        return tangentres_triton(x, y, k_curv=k, eps=self.eps)

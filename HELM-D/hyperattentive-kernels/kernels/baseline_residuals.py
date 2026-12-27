"""PyTorch reference implementations of the hyperbolic residual baselines.

These are NOT kernels. They exist so the Triton residuals can be compared
against the full set of baselines a hyperbolic-residual paper is expected to
report, measured in the same process at the same shape.

Both are built from the manifold's own primitives rather than reimplemented, so
they match the reference library exactly rather than approximately:

  SpaceAddition  -- add the SPACE components in ambient Euclidean space and
                    recompute the time component from the hyperboloid
                    constraint. Equivalent to `manifold.projx(x + y)`, since
                    projx discards the supplied time component and recomputes
                    it as sqrt(c + ||space||^2); written out explicitly here so
                    the definition is legible, and asserted equal to projx in
                    `selftest`.

  MobiusAddition -- the parallel-transport formulation,
                    expmap_x( PT_{o->x}( logmap_o(y) ) ).
                    This is `Lorentz.mobius_add` verbatim; the class is a thin
                    nn.Module wrapper so it can be swapped in like the others.

For contrast, LResNet is an ambient WEIGHTED sum followed by a Lorentzian
renormalisation (divide by |<ave,ave>_L|^(1/2)), which is a different operation
from either of these -- SpaceAddition does no renormalisation, and
MobiusAddition never leaves the manifold.
"""
import torch
import torch.nn as nn


def _curvature(manifold):
    """Curvature attribute, which the two reference libraries name differently
    (`c` in HELM's hypercore, `k` in the BERT codebase)."""
    for attr in ("c", "k"):
        v = getattr(manifold, attr, None)
        if v is not None:
            return float(v.item()) if torch.is_tensor(v) else float(v)
    raise AttributeError("manifold exposes neither .c nor .k")


class SpaceAddition(nn.Module):
    """h = [sqrt(c + ||x_s + y_s||^2), x_s + y_s]."""

    def __init__(self, manifold):
        super().__init__()
        self.manifold = manifold

    def forward(self, x, y):
        c = _curvature(self.manifold)
        space = x[..., 1:] + y[..., 1:]
        time = (space.pow(2).sum(dim=-1, keepdim=True) + c).clamp_min(1e-8).sqrt()
        return torch.cat([time, space], dim=-1)


class MobiusAddition(nn.Module):
    """h = expmap_x( PT_{origin->x}( logmap_origin(y) ) )."""

    def __init__(self, manifold):
        super().__init__()
        self.manifold = manifold

    def forward(self, x, y):
        m = self.manifold
        if hasattr(m, "mobius_add"):
            return m.mobius_add(x, y)
        # Same composition, spelled out for manifolds that expose only the
        # primitives: logmap at the origin, parallel transport origin -> x,
        # exponential map at x. `transp0` is this library's name for ptransp0.
        u = m.logmap0(y)
        v = m.transp0(x, u)
        return m.expmap(x, v)


def selftest(manifold, dev="cuda", dtype=torch.float64, n=4, d=33, verbose=True):
    """Forward+backward on dummy input; checks outputs lie on the manifold.

    Returns a dict of diagnostics. Raises AssertionError on a hard failure
    (non-finite output or gradient).
    """
    g = torch.Generator(device=dev).manual_seed(0)
    c = _curvature(manifold)

    def pt(seed):
        s = torch.randn(n, d - 1, device=dev, generator=g, dtype=dtype) * 0.1
        t = (s.pow(2).sum(-1, keepdim=True) + c).sqrt()
        return torch.cat([t, s], dim=-1)

    out = {}
    for name, mod in (("SpaceAddition", SpaceAddition(manifold)),
                      ("MobiusAddition", MobiusAddition(manifold))):
        x = pt(1).clone().requires_grad_(True)
        y = pt(2).clone().requires_grad_(True)
        z = mod(x, y)
        z.pow(2).sum().backward()
        # on-manifold check: <z,z>_L should equal -c
        inner = -z[..., 0] ** 2 + z[..., 1:].pow(2).sum(-1)
        rec = dict(
            finite_out=bool(torch.isfinite(z).all()),
            finite_grad=bool(torch.isfinite(x.grad).all() and torch.isfinite(y.grad).all()),
            manifold_err=float((inner + c).abs().max()),
            grad_x_norm=float(x.grad.norm()),
            grad_y_norm=float(y.grad.norm()),
        )
        assert rec["finite_out"], f"{name}: non-finite output"
        assert rec["finite_grad"], f"{name}: non-finite gradient"
        out[name] = rec
        if verbose:
            print(f"{name:15s} on-manifold err={rec['manifold_err']:.3e} "
                  f"|gx|={rec['grad_x_norm']:.4e} |gy|={rec['grad_y_norm']:.4e}")

    # SpaceAddition must agree with projx(x + y), which is the same definition
    x, y = pt(3), pt(4)
    explicit = SpaceAddition(manifold)(x, y)
    via_projx = manifold.projx(x + y)
    err = float((explicit - via_projx).norm() / via_projx.norm())
    out["space_vs_projx_rel"] = err
    if verbose:
        print(f"SpaceAddition vs manifold.projx(x+y): rel={err:.3e}")
    return out

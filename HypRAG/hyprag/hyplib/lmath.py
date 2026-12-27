"""Lorentz-model maps used by the models (verbatim subset of hyplib/manifolds/lmath.py)."""
import torch

from .math_utils import acosh, sqrt


def _inner(u, v, keepdim: bool = False, dim: int = -1):
    d = u.size(dim) - 1
    uv = u * v
    if keepdim is False:
        return -uv.narrow(dim, 0, 1).squeeze(dim) + uv.narrow(
            dim, 1, d
        ).sum(dim=dim, keepdim=False)
    else:
        # return torch.cat((-uv.narrow(dim, 0, 1), uv.narrow(dim, 1, d)), dim=dim).sum(
        #     dim=dim, keepdim=True
        # )
        return -uv.narrow(dim, 0, 1) + uv.narrow(dim, 1, d).sum(
            dim=dim, keepdim=True
        )


def _inner0(v, k: torch.Tensor, keepdim: bool = False, dim: int = -1):
    res = -v.narrow(dim, 0, 1) *  torch.sqrt(k)
    if keepdim is False:
        res = res.squeeze(dim)
    return res


def _dist0(x, k: torch.Tensor, keepdim: bool = False, dim: int = -1):
    d = -_inner0(x, k=k, dim=dim, keepdim=keepdim)
    return acosh(d / k)


def _norm(u, keepdim: bool = False, dim: int = -1):
    return sqrt(_inner(u, u, keepdim=keepdim))


def expmap0(u, *, k, dim=-1, norm_control=False):
    r"""
    Compute exponential map for Hyperboloid from :math:`0`.

    Parameters
    ----------
    u : tensor
        speed vector on Hyperboloid
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension for operations

    Returns
    -------
    tensor
        :math:`\gamma_{0, u}(1)` end point
    """
    return _expmap0(u, k, dim=dim, norm_control=norm_control)


def _expmap0(u, k: torch.Tensor, dim: int = -1, norm_control = False):
    nomin = _norm(u, keepdim=True, dim=dim).clamp_max(50)
    if norm_control:
        denom = (nomin / torch.sqrt(k)).clamp_max(1)
    else:
        denom = (nomin / torch.sqrt(k))
    l_v = torch.cosh(denom) * torch.sqrt(k)
    r_v = torch.sqrt(k) * torch.sinh(denom) * u / nomin
    dn = r_v.size(dim) - 1
    p = torch.cat((l_v + r_v.narrow(dim, 0, 1), r_v.narrow(dim, 1, dn)), dim)
    return p


def logmap0(y, *, k, dim=-1, is_tan_normalize):
    r"""
    Compute logarithmic map for :math:`y` from :math:`0` on the manifold.

    Parameters
    ----------
    y : tensor
        target point on Hyperboloid
    k : tensor
        manifold negative curvature
    dim : int
        reduction dimension for operations

    Returns
    -------
    tensor
        tangent vector that transports :math:`0` to :math:`y`
    """
    return _logmap0(y, k=k, dim=dim, is_tan_normalize = is_tan_normalize)


def _logmap0(y, k, dim: int = -1 , is_tan_normalize = False):
        dist_ = _dist0(y, k=k, dim=dim, keepdim=True)
        nomin_ = 1.0 / k * _inner0(y, k=k, keepdim=True) * torch.sqrt(k)
        dn = y.size(dim) - 1
        nomin = torch.cat((nomin_ + y.narrow(dim, 0, 1), y.narrow(dim, 1, dn)), dim)
        denom = _norm(nomin, keepdim=True)
        return dist_ * nomin / denom



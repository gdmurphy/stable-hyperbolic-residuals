"""The Lorentz (hyperboloid) manifold, reduced to the members the models use.

Subset of ``hyplib/manifolds/lorentzian.py``. ``k`` is a geoopt parameter (frozen unless
``learnable``) and ``c`` aliases it; both appear in every state dict that holds a manifold,
so the aliasing is kept for checkpoint compatibility.
"""
from collections import defaultdict

import torch
from geoopt import Lorentz as LorentzOri

from . import lmath


class Lorentz(LorentzOri):
    """
    Hyperboloid Manifold class.
    for x in (d+1)-dimension Euclidean space
    -x0^2 + x1^2 + x2^2 + … + xd = -c, x0 > 0, c > 0
    negative curvature - 1 / c
    """

    def __init__(self, c=1.0, learnable=False):
        super(Lorentz, self).__init__(c, learnable=learnable)
        self.max_norm = 50.0
        self.min_norm = 1e-6
        self.eps = defaultdict(lambda: 1e-6)
        self.eps.update({
            torch.float32: 1e-6,
            torch.float64: 1e-8,
        })
        self.name = 'Lorentz'
        self.c = self.k

    def l_inner(self, x, y, keep_dim=False, dim=-1):
        return lmath._inner(x, y, keep_dim, dim)

    def add_time(self, x):
        space_norm2 = (x ** 2).sum(dim=-1, keepdim=True)
        time_sq = space_norm2 + self.c
        time_sq = torch.clamp(time_sq, min=1e-4)
        x_time = torch.sqrt(time_sq)
        return torch.cat([x_time, x], dim=-1)

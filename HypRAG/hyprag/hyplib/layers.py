"""Lorentz layers used by the ALBert encoder.

Ported from ``hyplib/nn/conv/conv_util_layers.py``, ``hyplib/nn/linear/lorentz_linear.py`` and
``hyplib/models/lorentz_feedforward.py``, keeping only the code paths the Stage 1 models take.
Attribute names (``manifold``, ``c``, ``linear``, ``layer``, ``w_y``, ``weight``, ...) are
unchanged because they determine the state-dict keys of the published checkpoints.
"""
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.nn.init as init

from . import lmath


class LorentzLinear(nn.Module):
    """Fully hyperbolic Lorentz linear layer: a Euclidean map of the full point, then a new time coordinate."""

    def __init__(self, manifold_in, in_features, out_features, bias=True):
        super().__init__()
        self.in_features = in_features  # time dimension already accounted for
        self.out_features = out_features
        self.bias = bias
        self.manifold = manifold_in
        self.c = manifold_in.c
        self.manifold_out = None
        self.linear = nn.Linear(self.in_features, self.out_features, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        init.xavier_uniform_(self.linear.weight, gain=math.sqrt(2))
        if self.bias:
            init.constant_(self.linear.bias, 0)

    def forward(self, x):
        x_space = self.linear(x)
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-8).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class LorentzActivation(nn.Module):
    def __init__(self, manifold_in, activation):
        super().__init__()
        self.manifold = manifold_in
        self.manifold_out = None
        self.activation = activation
        self.c = manifold_in.c

    def forward(self, x):
        x_space = x[..., 1:]
        x_space = self.activation(x_space)
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-6).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class LorentzLayerNorm(nn.Module):
    """LayerNorm on the spatial coordinates, then a new time coordinate."""

    def __init__(self, manifold_in, in_features):
        super().__init__()
        self.in_features = in_features
        self.manifold = manifold_in
        self.c = manifold_in.c
        self.manifold_out = None
        self.layer = nn.LayerNorm(self.in_features)
        self.reset_parameters()

    def reset_parameters(self):
        self.layer.reset_parameters()

    def forward(self, x):
        x_space = self.layer(x[..., 1:])
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-6).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class LResNet(nn.Module):
    """Pairwise Lorentzian residual: re-project x + w_y * y onto the hyperboloid, then rescale space.

    The Stage 1 models always use a fixed ``scale`` (4 * sqrt(hidden_size)) and a learnable
    scalar ``w_y`` initialised to 1.
    """

    def __init__(self, manifold_in, scale):
        super().__init__()
        self.manifold = manifold_in
        self.w_y = nn.Parameter(torch.tensor(1.0))
        self.scale = scale
        self.c = manifold_in.c
        self.manifold_out = None

    def forward(self, x, y):
        ave = x + y * self.w_y
        denom = (-self.manifold.l_inner(ave, ave, dim=-1, keep_dim=True)).abs().clamp_min(1e-6).sqrt()
        x = self.c.sqrt() * ave / denom
        x_space = self.scale * x[..., 1:]
        x_time = ((x_space ** 2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-6).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class TangentAttnRes(nn.Module):
    """
    Attention residual taken in the tangent space at the origin.

    The caller keeps a running list of *tangent* vectors -- the token embedding and every
    attn/mlp output, each mapped through ``logmap0`` exactly once when it is produced
    (``to_tangent``). This module scores each accumulated vector with an ``nn.Linear``,
    softmaxes over them, takes the weighted (Euclidean) mean and maps it back with ``expmap0``.
    Softmax weights sum to one, so the result is a convex combination of the inputs and its
    norm cannot compound with depth; there is no post-hoc scaling step.

    All arithmetic runs in the caller's dtype (native BF16 under DeepSpeed BF16 training).
    The scorer starts at zero, so the residual begins as a uniform tangent-space midpoint.
    """

    def __init__(self, manifold_in, dim: int):
        super().__init__()
        self.manifold = manifold_in
        self.manifold_out = None
        self.weight = nn.Linear(dim + 1, 1)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        """Restore the uniform-attention initialization."""
        nn.init.zeros_(self.weight.weight)
        if self.weight.bias is not None:
            nn.init.zeros_(self.weight.bias)

    def to_tangent(self, x: torch.Tensor) -> torch.Tensor:
        return lmath.logmap0(x, k=self.manifold.c, is_tan_normalize=False)

    def forward(self, all_outputs: torch.Tensor, end_idx: int) -> torch.Tensor:
        """
        Args:
            all_outputs: (..., 1+2L, dim+1) tangent vectors, stacked from the running list.
            end_idx: number of filled slots to include in the midpoint.
        Returns:
            Lorentz point (..., dim+1): expmap0 of the weighted midpoint of all_outputs[:end_idx].
        """
        active = all_outputs[..., :end_idx, :]                # (..., l, dim+1)
        res_weights = F.softmax(self.weight(active), dim=-2)  # (..., l, 1)
        tangent = (res_weights * active).sum(dim=-2)          # (..., dim+1)
        return lmath.expmap0(tangent, k=self.manifold.c)


class LorentzFeedForward(nn.Module):
    """Gated (SwiGLU-style) Lorentz MLP: w2(silu(w1 x) * w3 x) on the spatial coordinates."""

    def __init__(self, manifold, dim: int, inter_dim: int):
        super().__init__()
        self.manifold = manifold
        self.c = manifold.c
        self.w1 = LorentzLinear(self.manifold, dim, inter_dim - 1)
        self.w2 = LorentzLinear(self.manifold, inter_dim, dim - 1)
        self.w3 = LorentzLinear(self.manifold, dim, inter_dim - 1)
        self.act = LorentzActivation(self.manifold, F.silu)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1_space = self.act(self.w1(x))[..., 1:]
        x3_space = self.w3(x)[..., 1:]
        x_space = x1_space * x3_space
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.c).clamp_min(1e-6).sqrt()
        x = torch.cat([x_time, x_space], dim=-1)
        return self.w2(x)

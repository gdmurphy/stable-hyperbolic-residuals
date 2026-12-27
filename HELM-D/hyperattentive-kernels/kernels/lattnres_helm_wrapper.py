"""HELM-facing wrapper for the LAttnRes Triton kernel.

The kernel MATH is unchanged from `lattnres_triton_bwd.py`: the reference
`LAttnRes.forward` computes a softmax-weighted Lorentzian centroid via
`manifold.lorentzian_centroid`, which is `sqrt(c)*ave/|<ave,ave>_L|^(1/2)` --
the same expression the kernel fuses. Only the surrounding interface differs,
so no new derivation is needed (unlike TangentResidual/TangentAttnRes, whose
lmath convention genuinely changed).

Interface differences from the older HELM revision the kernel was first written
against:

    older revision              the reference attn-res
    --------------------------  --------------------------------------------
    self.weight_proj            self.weight            (nn.Linear(dim+1, 1))
    logits / tau                no temperature         (tau == 1)
    eps passed in (1e-4)        manifold.eps[dtype]    (1e-6 fp32 / 1e-8 fp64)
    num_heads, layer_scale_route  uniform, hyp_weight, anchor_last

The three new routing modes are REJECTED rather than ignored: `uniform` has no
scorer, `hyp_weight` scores by negative squared Lorentzian distance against a
ManifoldParameter, and `anchor_last` overwrites the newest logit with a
constant. None is what the kernel computes, and silently ignoring any of them
would yield a module that runs and returns wrong numbers -- the same failure
mode as the dropped `use_scale`.

Part of the hyperattentive-kernels project. MIT licensed; see LICENSE.
"""
import torch
import torch.nn as nn

from .lattnres_triton_bwd import lattnres_triton


class TritonLAttnResHelm(nn.Module):
    """Drop-in for the reference `LAttnRes` (default linear-scorer routing)."""

    def __init__(self, manifold, dim, manifold_out=None):
        super().__init__()
        self.manifold = manifold
        self.manifold_out = manifold_out
        self.weight = nn.Linear(dim + 1, 1)
        nn.init.zeros_(self.weight.weight)
        nn.init.zeros_(self.weight.bias)
        self.scale = None
        self.learned_scale = False

    @torch.no_grad()
    def load_from(self, mod):
        """Copy parameters and post-processing config from a reference module.

        Raises on any routing mode the kernel does not implement.
        """
        for flag, why in (
            ('uniform', 'equal-weight centroid with no scorer'),
            ('hyp_weight', 'hyperbolic query scored by Lorentzian distance'),
            ('anchor_last', 'newest logit overwritten with a constant'),
        ):
            if getattr(mod, flag, False):
                raise ValueError(
                    f'TritonLAttnResHelm does not implement {flag}=True '
                    f'({why}); the kernel computes a linear-scorer softmax '
                    'centroid. Use the PyTorch LAttnRes.')
        if not isinstance(getattr(mod, 'weight', None), nn.Linear):
            raise ValueError(
                'expected an nn.Linear scorer on `weight`; got '
                f'{type(getattr(mod, "weight", None)).__name__}')
        self.weight.weight.copy_(mod.weight.weight)
        self.weight.bias.copy_(mod.weight.bias)
        self.manifold = mod.manifold
        self.manifold_out = getattr(mod, 'manifold_out', None)
        self.scale = getattr(mod, 'scale', None)
        self.learned_scale = getattr(mod, 'learned_scale', False)
        return self

    def forward(self, all_outputs, end_idx):
        active = all_outputs[..., :end_idx, :]
        c = self.manifold.c
        cv = float(c.item()) if torch.is_tensor(c) else float(c)
        # match the reference's dtype-dependent eps, which comes from the
        # manifold rather than being a fixed constant
        eps = self.manifold.eps[active.dtype] if hasattr(self.manifold, 'eps') else 1e-6
        x = lattnres_triton(active, self.weight.weight, self.weight.bias,
                            tau=1.0, c=cv, eps=float(eps))
        if self.scale is not None:
            sc = self.scale.exp() if self.learned_scale else self.scale
            x_space = sc * x[..., 1:]
            x_time = ((x_space ** 2).sum(dim=-1, keepdim=True)
                      + cv).clamp_min(1e-4).sqrt()
            x = torch.cat([x_time, x_space], dim=-1)
        if self.manifold_out is not None:
            x = x * (self.manifold_out.c / c).sqrt()
        return x

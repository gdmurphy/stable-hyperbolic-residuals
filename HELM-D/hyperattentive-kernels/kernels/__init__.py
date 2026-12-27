"""Triton kernels for hyperbolic attention-routed residuals.

Two families are exported.

FORWARD-ONLY (original): drop-in for the forward pass only. They raise
RuntimeError if handed inputs that require grad -- use the PyTorch modules, or
the forward+backward classes below, for training.

    TritonLAttnRes, TritonTangentAttnRes

FORWARD+BACKWARD: training-capable, implemented as `torch.autograd.Function`
subclasses so gradients flow normally. All three pass `torch.autograd.gradcheck`
at fp64 and match the PyTorch reference's own autograd to ~1e-16 (fp64) /
~1e-7 (fp32).

    TritonTangentResidual        (parameter-free pairwise tangent residual)
    TritonTangentAttnResFull     (softmax-weighted tangent mean -> expmap0)
    TritonLAttnResFull           (softmax-weighted Lorentzian centroid)

The `...Full` suffix distinguishes the training-capable classes from the
published forward-only ones of the same operator; the forward-only names are
kept unchanged so existing callers are unaffected.
"""
from .lattnres_triton import TritonLAttnRes, lattnres_forward_triton
from .tangentattnres_triton import (TritonTangentAttnRes,
                                    tangentattnres_forward_triton)

from .tangentres_triton_bwd import TritonTangentResidual, tangentres_triton
from .tangentattnres_triton_bwd import (TritonTangentAttnResFull,
                                        tangentattnres_triton)
from .lattnres_triton_bwd import TritonLAttnResFull, lattnres_triton

__all__ = [
    # forward-only
    'TritonLAttnRes', 'TritonTangentAttnRes',
    'lattnres_forward_triton', 'tangentattnres_forward_triton',
    # forward + backward
    'TritonTangentResidual', 'TritonTangentAttnResFull', 'TritonLAttnResFull',
    'tangentres_triton', 'tangentattnres_triton', 'lattnres_triton',
]

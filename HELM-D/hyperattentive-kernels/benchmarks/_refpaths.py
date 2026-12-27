"""Locate the PyTorch reference implementations these benchmarks compare against.

The references live in the model repos, not here, so their locations are given
by environment variables rather than hard-coded paths:

    HELM_PATH             checkout containing
                          helm/hypercore/nn/conv/conv_util_layers.py  (LAttnRes)
                          helm/hypercore/manifolds/lorentzian.py
    HYPERBOLIC_LLM_PATH   checkout containing modeling.py and manifolds/
                          (TangentResidual, TangentAttnRes, BertModel)

Example:
    export HELM_PATH=/path/to/helm
    export HYPERBOLIC_LLM_PATH=/path/to/hyperbolic_llm_attnres
"""
import os
import sys


def add(*names):
    """Put the requested reference checkouts on sys.path; explain if unset."""
    missing = []
    for n in names:
        p = os.environ.get(n)
        if not p:
            missing.append(n)
        elif not os.path.isdir(p):
            missing.append(f'{n} (set to {p!r}, which is not a directory)')
        else:
            sys.path.insert(0, p)
    if missing:
        raise SystemExit(
            'Missing reference checkout(s): ' + ', '.join(missing) + '\n'
            + __doc__)
    # the kernels package itself
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

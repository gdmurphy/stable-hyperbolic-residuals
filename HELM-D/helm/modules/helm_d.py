import re
import math

import torch
import torch.utils.checkpoint
from torch.utils.checkpoint import checkpoint as torch_checkpoint

import helm.hypercore.nn as nn
from helm.hypercore.manifolds import Lorentz, lmath
from helm.hypercore.models import LorentzFeedForward

# Residual connections selectable per HELM-D model.
#   lresnet         LResNet, the original HELM-D residual (fixed scale 4*sqrt(width))
#   spacelike       space-like addition (NaiveResidual)
#   mobius          Mobius / parallel-transport addition (ParallelTransport)
#   tangentres      TangentRes (sum in the tangent space at the origin)
#   lattnres        LAttnRes (learned softmax Lorentzian centroid over all outputs)
#   tangentattnres  TangentAttnRes (learned softmax midpoint in the tangent space)
PAIRWISE = {"lresnet", "spacelike", "mobius", "tangentres"}
STACKED = {"lattnres", "tangentattnres"}
RESIDUALS = sorted(PAIRWISE | STACKED)


def _stack_and_apply(res, end_idx, *outputs):
    return res(torch.stack(outputs, dim=-2), end_idx=end_idx)


def apply_stacked_residual(res, all_outputs, end_idx, history="stack"):
    if history == "stack" or not (torch.is_grad_enabled() and any(o.requires_grad for o in all_outputs)):
        return _stack_and_apply(res, end_idx, *all_outputs)
    return torch.utils.checkpoint.checkpoint(
        _stack_and_apply, res, end_idx, *all_outputs, use_reentrant=False, preserve_rng_state=False)


def precompute_theta_pos_frequencies(head_dim, seq_len, theta: float = 10000.0):
    head_dim -= 1
    assert head_dim % 2 == 0, "Dimension must be divisible by 2"
    theta_numerator = torch.arange(0, head_dim, 2).float()
    theta = 1.0 / (theta ** (theta_numerator / head_dim)) # (Head_Dim / 2)
    m = torch.arange(seq_len)
    freqs = torch.outer(m, theta).float()
    freqs_complex = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_complex


def make_residual(residual, manifold, d_model, uniform=False):
    if residual == "lresnet":
        return nn.LResNet(manifold, use_scale=True, scale=4.0 * math.sqrt(d_model))
    if residual == "spacelike":
        return nn.NaiveResidual(manifold)
    if residual == "mobius":
        return nn.ParallelTransport(manifold)
    if residual == "tangentres":
        return nn.TangentResidual(manifold)
    if residual == "lattnres":
        return nn.LAttnRes(manifold, d_model - 1, uniform=uniform)
    if residual == "tangentattnres":
        return nn.TangentAttnRes(manifold, d_model - 1, uniform=uniform)
    raise ValueError(f"unknown residual {residual!r}; expected one of {RESIDUALS}")


class _LTransformerDecoderBlock(torch.nn.Module):
    """
    A single Transformer block for the decoder.
    - Uses **masked** self-attention (causal).
    - Uses hyperbolic normalization and activation.
    """

    def __init__(self, manifold, d_model: int, n_head: int, ffn_dim: int | None = None,
                 residual: str = "lresnet", uniform: bool = False, history: str = "stack"):
        super().__init__()
        dim_per_head = d_model // n_head
        self.manifold = manifold
        self.attn = nn.LorentzMultiheadAttention(
            manifold, dim_per_head, dim_per_head, n_head,
            attention_type='full', trans_heads_concat=True
        )
        self.ln_1 = nn.LorentzRMSNorm(manifold, d_model - 1)

        # MLP (Feed-forward network). FFN width defaults to 4 * d_model.
        if ffn_dim is None:
            ffn_dim = d_model * 4
        self.mlp = LorentzFeedForward(manifold, d_model, ffn_dim)
        self.ln_2 = nn.LorentzRMSNorm(manifold, d_model - 1)

        # Stacked residuals read every output so far (all_outputs) instead of
        # composing pairwise with the running stream.
        self.stacked = residual in STACKED
        self.history = history
        self.tangent_attnres = residual == "tangentattnres"
        self.res1 = make_residual(residual, manifold, d_model, uniform)
        self.res2 = make_residual(residual, manifold, d_model, uniform)

    def _push(self, all_outputs, y):
        """Record a block output in the accumulator the stacked residuals read."""
        if self.tangent_attnres:
            y = lmath.logmap0(y, k=self.manifold.c, is_tan_normalize=False)
        all_outputs.append(y)

    def forward(self, x, attn_mask=None, rope=None, all_outputs=None, layer_idx=0):
        lx = self.ln_1(x)
        ax = self.attn(lx, lx, output_attentions=False, mask=attn_mask, rot_pos=rope)
        if self.stacked:
            self._push(all_outputs, ax)
            x = apply_stacked_residual(self.res1, all_outputs, 2 * layer_idx + 2, self.history)
        else:
            x = self.res1(x, ax)
        mlp_out = self.mlp(self.ln_2(x))
        if self.stacked:
            self._push(all_outputs, mlp_out)
            x = apply_stacked_residual(self.res2, all_outputs, 2 * layer_idx + 3, self.history)
        else:
            x = self.res2(x, mlp_out)
        return x


class LTransformerDecoder(torch.nn.Module):
    """
    HELM-D: a decoder-only Transformer (like LLAMA) in the Lorentz model that:
    - Uses **causal attention mask** (future tokens are masked).
    - Outputs **logits** for next-token prediction.

    arch is `L{layers}_W{width}_A{heads}`; the 1x/2x models are
    L6_W390_A6 and L6_W780_A12. RoPE needs width/heads to be odd (65 here).
    """

    def __init__(
        self,
        manifold_in: Lorentz,
        manifold_hidden: Lorentz,
        manifold_out: Lorentz,
        arch: str,
        vocab_size: int,
        context_length: int,
        residual: str = "lresnet",
        uniform: bool = False,
        history: str = "stack",
        grad_checkpoint: bool = False,
    ):
        super().__init__()
        if history not in ("stack", "shared"):
            raise ValueError(f"history must be 'stack' or 'shared', got {history!r}")
        # Recompute each block's activations in the backward pass instead of storing
        # them (torch.utils.checkpoint, non-reentrant). Same numerics, ~1/3 more compute,
        # and activation memory no longer grows with depth beyond the block inputs.
        self.grad_checkpoint = grad_checkpoint
        if uniform and residual not in STACKED:
            raise ValueError(f"uniform weights only apply to {sorted(STACKED)}, not {residual!r}")
        self.residual = residual
        self.tangent_attnres = residual == "tangentattnres"
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.manifold_in = manifold_in
        self.manifold_hidden = manifold_hidden
        self.manifold_out = manifold_out

        # Parse architecture string
        self.layers = int(re.search(r"L(\d+)", arch).group(1))
        self.width = int(re.search(r"W(\d+)", arch).group(1))
        _attn = re.search(r"A(\d+)", arch)
        self.heads = int(_attn.group(1)) if _attn else self.width // 64
        self.ffn_dim = self.width * 4
        # Token Embeddings (Lorentz)
        self.token_embed = nn.LorentzEmbeddings(manifold_in, vocab_size, self.width, manifold_out=manifold_hidden, posit_embed=False)

        # Transformer Blocks (Decoder Only)
        self.resblocks = torch.nn.ModuleList([
            _LTransformerDecoderBlock(manifold_hidden, self.width, self.heads, ffn_dim=self.ffn_dim,
                                      residual=residual, uniform=uniform, history=history)
            for _ in range(self.layers)
        ])

        # Final normalization and projection
        self.ln_final = nn.LorentzRMSNorm(manifold_hidden, self.width - 1)
        self.final_proj = nn.LorentzLinear(
            manifold_hidden, self.width, self.width - 1, manifold_out=manifold_hidden
        )

        self.mapping = torch.nn.Linear(self.width, self.vocab_size, bias=False)

        # **Causal Attention Mask (Precomputed)**
        attn_mask = torch.triu(
            torch.full((context_length, context_length), float("-inf")), diagonal=1
        )
        self.register_buffer("attn_mask", attn_mask.bool())
        rope_vals = precompute_theta_pos_frequencies(self.width // self.heads, self.context_length)
        self.register_buffer("freqs_complex", rope_vals)

    def forward(self, text_tokens: torch.Tensor, attn_mask: torch.Tensor | None = None):
        """
        Args:
            text_tokens: Input token IDs, (batch, seq_len)
            attn_mask: Optional (batch, seq_len, seq_len) boolean mask, True = masked,
                OR-ed with the causal mask
        Returns:
            logits: (batch, seq_len, vocab_size), float32
        """
        max_len = text_tokens.shape[-1]
        causal = self.attn_mask[:max_len, :max_len]
        if attn_mask is not None:                      # (B, N, N)
            _attn_mask = causal.unsqueeze(0) | attn_mask
        else:
            _attn_mask = causal

        # shape: (batch_size, context_length, width)
        token_embeddings = self.token_embed(text_tokens)
        freqs_cis = self.freqs_complex[:max_len]

        # Accumulator for the stacked residuals: the token embedding, then two
        # entries (attn, ffn) per block. TangentAttnRes aggregates in the tangent
        # space at the origin, so it is seeded with the mapped embedding.
        if self.tangent_attnres:
            all_outputs = [lmath.logmap0(token_embeddings, k=self.manifold_hidden.c, is_tan_normalize=False)]
        else:
            all_outputs = [token_embeddings]

        decoder_features = token_embeddings
        stacked = self.residual in STACKED
        for layer_idx, block in enumerate(self.resblocks):
            if self.grad_checkpoint and self.training and torch.is_grad_enabled():
                # The block appends its attn/ffn outputs to all_outputs. Checkpointing
                # replays the block in the backward pass, so it gets a fresh copy of the
                # list each time and hands back the new entries instead of mutating ours.
                def run(x, *prev, _block=block, _idx=layer_idx):
                    outs = list(prev) if stacked else None
                    y = _block(x, _attn_mask, freqs_cis, all_outputs=outs, layer_idx=_idx)
                    return (y,) + (tuple(outs[len(prev):]) if stacked else ())
                res = torch_checkpoint(run, decoder_features, *(all_outputs if stacked else ()),
                                       use_reentrant=False)
                decoder_features = res[0]
                if stacked:
                    all_outputs.extend(res[1:])
            else:
                decoder_features = block(
                    decoder_features, _attn_mask, freqs_cis,
                    all_outputs=all_outputs, layer_idx=layer_idx
                )

        decoder_features = self.final_proj(decoder_features)
        decoder_features = self.ln_final(decoder_features)
        return self.mapping(decoder_features).float()

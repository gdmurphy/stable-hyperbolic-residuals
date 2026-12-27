from datasets import load_from_disk
import torch
from collections import OrderedDict
from collections.abc import Mapping
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
import re
from tqdm import tqdm
from typing import Tuple, Optional, Literal
import sys
from torch.optim import AdamW
from accelerate.utils import set_seed
from torch.utils.data import DataLoader
from accelerate import DistributedDataParallelKwargs, Accelerator
from torch.optim.lr_scheduler import LambdaLR
import math
from typing import Literal
import numpy as np
from dataclasses import dataclass
import os
import time
import torch.nn.functional as F
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoTokenizer
import random
import torch.distributed as dist

attn_impl: Literal["naive", "absorb"] = "naive"
global world_size, rank
world_size = dist.get_world_size() if dist.is_initialized() else 1
rank = dist.get_rank() if dist.is_initialized() else 0

def get_cosine_schedule_with_warmup(
    optimizer,
    num_warmup_steps: int,
    num_training_steps: int,
    min_lr_ratio: float = 0.1,
    num_processes = 1
    ):
        def lr_lambda(current_step):
            current_step = current_step//num_processes
            if current_step < num_warmup_steps:
                # Linear warm-up
                return current_step / num_warmup_steps
            else:
                # Cosine decay
                progress = (current_step - num_warmup_steps) / (num_training_steps - num_warmup_steps)
                cosine_decay = 0.5 * (1 + math.cos(math.pi * progress))
                return cosine_decay * (1 - 0.1) + min_lr_ratio
            
        return LambdaLR(optimizer, lr_lambda)

def sequence_balance_loss(scores: torch.Tensor, indices: torch.Tensor, alpha: float) -> torch.Tensor:
    if scores.numel() == 0:
        return scores.new_tensor(0.0)
    N, E = scores.size()
    k    = indices.size(1)

    freq = torch.bincount(indices.flatten(), minlength=E).float()
    freq = freq * (E / (k * N))                      # rescale so sum=1


    probs = scores / scores.sum(dim=-1, keepdim=True)
    P     = probs.mean(dim=0)

    return alpha * (freq * P).sum()

@dataclass
class DeepSeekModelArgs:
    """
    Data class for defining model arguments and hyperparameters.

    Attributes:
        max_batch_size (int): Maximum batch size.
        max_seq_len (int): Maximum sequence length.
        dtype (Literal["bf16", "fp8"]): Data type for computations.
        vocab_size (int): Vocabulary size.
        dim (int): Model dimension.
        inter_dim (int): Intermediate dimension for MLP layers.
        moe_inter_dim (int): Intermediate dimension for MoE layers.
        n_layers (int): Number of transformer layers.
        n_dense_layers (int): Number of dense layers in the model.
        n_heads (int): Number of attention heads.
        n_routed_experts (int): Number of routed experts for MoE layers.
        n_shared_experts (int): Number of shared experts for MoE layers.
        n_activated_experts (int): Number of activated experts in MoE layers.
        n_expert_groups (int): Number of expert groups.
        n_limited_groups (int): Number of limited groups for MoE routing.
        score_func (Literal["softmax", "sigmoid"]): Scoring function for MoE routing.
        route_scale (float): Scaling factor for routing scores.
        q_lora_rank (int): LoRA rank for query projections.
        kv_lora_rank (int): LoRA rank for key-value projections.
        qk_nope_head_dim (int): Dimension for query-key projections without positional embeddings.
        qk_rope_head_dim (int): Dimension for query-key projections with rotary embeddings.
        v_head_dim (int): Dimension for value projections.
        original_seq_len (int): Original sequence length.
        rope_theta (float): Base for rotary positional encoding.
        rope_factor (float): Scaling factor for extended sequence lengths.
        beta_fast (int): Fast beta correction factor.
        beta_slow (int): Slow beta correction factor.
        mscale (float): Scaling factor for extended attention.
    """
    max_batch_size: int = 8
    max_seq_len: int = 2048
    dtype: Literal["bf16", "fp8"] = "bf16"
    vocab_size: int = 128256
    dim: int = 384
    inter_dim: int = 384*4
    moe_inter_dim: int = 384*2
    n_layers: int = 6
    n_dense_layers: int = 1
    n_heads: int = 6
    # moe
    n_routed_experts: int = 4
    n_shared_experts: int = 1
    n_activated_experts: int = 2
    n_expert_groups: int = 1
    n_limited_groups: int = 1
    score_func: Literal["softmax", "sigmoid"] = "softmax"
    route_scale: float = 1.
    bias_update_speed: float = 0.005
    seq_bal_alpha:     float = 1e-4
    # mla
    q_lora_rank: int = 0
    kv_lora_rank: int = 64
    qk_nope_head_dim: int = 32
    qk_rope_head_dim: int = 16
    v_head_dim: int = 32
    # yarn
    original_seq_len: int = 2048
    rope_theta: float = 10000.0
    rope_factor: float = 40
    beta_fast: int = 32
    beta_slow: int = 1
    # residual
    attnres: bool = False

class RMSNorm(nn.Module):
    """
    Root Mean Square Layer Normalization (RMSNorm).

    Args:
        dim (int): Dimension of the input tensor.
        eps (float): Epsilon value for numerical stability. Defaults to 1e-6.
    """
    def __init__(self, dim: int, eps: float = 1e-4):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.ones(dim))

    def forward(self, x: torch.Tensor):
        return F.rms_norm(x, (self.dim,), self.weight, self.eps)

def precompute_freqs_cis(args) -> torch.Tensor:
    """
    Precomputes frequency-based complex exponential values for rotary positional embeddings.

    Args:
        args (ModelArgs): Model arguments containing positional embedding parameters.

    Returns:
        torch.Tensor: Precomputed complex exponential values for positional embeddings.
    """
    dim = args.qk_rope_head_dim
    seqlen = args.max_seq_len
    beta_fast = args.beta_fast
    beta_slow = args.beta_slow
    base = args.rope_theta
    factor = args.rope_factor

    def find_correction_dim(num_rotations, dim, base, max_seq_len):
        """
        Computes the correction dimension for a given number of rotations in the rotary positional embedding.

        Args:
            num_rotations (float): Number of rotations to compute the correction for.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            float: The correction dimension based on the input parameters.
        """
        return dim * math.log(max_seq_len / (num_rotations * 2 * math.pi)) / (2 * math.log(base))

    def find_correction_range(low_rot, high_rot, dim, base, max_seq_len):
        """
        Computes the range of correction dimensions for rotary positional embeddings.

        Args:
            low_rot (float): Lower bound for the number of rotations.
            high_rot (float): Upper bound for the number of rotations.
            dim (int): Dimensionality of the embedding space.
            base (float): Base value for the exponential computation.
            max_seq_len (int): Maximum sequence length.

        Returns:
            Tuple[int, int]: The range of correction dimensions (low, high), clamped to valid indices.
        """
        low = math.floor(find_correction_dim(low_rot, dim, base, max_seq_len))
        high = math.ceil(find_correction_dim(high_rot, dim, base, max_seq_len))
        return max(low, 0), min(high, dim-1)

    def linear_ramp_factor(min, max, dim):
        """
        Computes a linear ramp function used to smooth values between a minimum and maximum range.

        Args:
            min (float): Minimum value for the ramp function.
            max (float): Maximum value for the ramp function.
            dim (int): Dimensionality of the ramp tensor.

        Returns:
            torch.Tensor: A tensor of shape (dim,) with values linearly interpolated between 0 and 1,
                clamped to the range [0, 1].
        """
        if min == max:
            max += 0.001
        linear_func = (torch.arange(dim, dtype=torch.float32) - min) / (max - min)
        ramp_func = torch.clamp(linear_func, 0, 1)
        return ramp_func

    freqs = 1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32) / dim))
    if seqlen > args.original_seq_len:
        low, high = find_correction_range(beta_fast, beta_slow, dim, base, args.original_seq_len)
        smooth = 1 - linear_ramp_factor(low, high, dim // 2)
        freqs = freqs / factor * (1 - smooth) + freqs * smooth

    t = torch.arange(seqlen)
    freqs = torch.outer(t, freqs)
    freqs_cis = torch.polar(torch.ones_like(freqs), freqs)
    return freqs_cis


def apply_rotary_emb(x: torch.Tensor, freqs_cis: torch.Tensor) -> torch.Tensor:
    """
    Applies rotary positional embeddings to the input tensor.

    Args:
        x (torch.Tensor): Input tensor with positional embeddings to be applied.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for positional embeddings.

    Returns:
        torch.Tensor: Tensor with rotary embeddings applied.
    """
    dtype = x.dtype
    x = torch.view_as_complex(x.float().view(*x.shape[:-1], -1, 2))
    freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    y = torch.view_as_real(x * freqs_cis).flatten(3)
    return y.to(dtype)

class MLA(nn.Module):
    """
    Multi-Head Latent Attention (MLA) Layer.

    Attributes:
        dim (int): Dimensionality of the input features.
        n_heads (int): Number of attention heads.
        n_local_heads (int): Number of local attention heads for distributed systems.
        q_lora_rank (int): Rank for low-rank query projection.
        kv_lora_rank (int): Rank for low-rank key/value projection.
        qk_nope_head_dim (int): Dimensionality of non-positional query/key projections.
        qk_rope_head_dim (int): Dimensionality of rotary-positional query/key projections.
        qk_head_dim (int): Total dimensionality of query/key projections.
        v_head_dim (int): Dimensionality of value projections.
        softmax_scale (float): Scaling factor for softmax in attention computation.
    """
    def __init__(self, args):
        super().__init__()
        self.dim = args.dim
        self.n_heads = args.n_heads
        self.n_local_heads = args.n_heads
        self.q_lora_rank = args.q_lora_rank
        self.kv_lora_rank = args.kv_lora_rank
        self.qk_nope_head_dim = args.qk_nope_head_dim
        self.qk_rope_head_dim = args.qk_rope_head_dim
        self.qk_head_dim = args.qk_nope_head_dim + args.qk_rope_head_dim
        self.v_head_dim = args.v_head_dim

        if self.q_lora_rank == 0:
            self.wq = nn.Linear(self.dim, self.n_heads * self.qk_head_dim)
        else:
            self.wq_a = nn.Linear(self.dim, self.q_lora_rank)
            self.q_norm = RMSNorm(self.q_lora_rank)
            self.wq_b = nn.Linear(self.q_lora_rank, self.n_heads * self.qk_head_dim)
        self.wkv_a = nn.Linear(self.dim, self.kv_lora_rank + self.qk_rope_head_dim)
        self.kv_norm = RMSNorm(self.kv_lora_rank)
        self.wkv_b = nn.Linear(self.kv_lora_rank, self.n_heads * (self.qk_nope_head_dim + self.v_head_dim))
        self.wo = nn.Linear(self.n_heads * self.v_head_dim, self.dim)
        self.softmax_scale = self.qk_head_dim ** -0.5
        if args.max_seq_len > args.original_seq_len:
            mscale = 0.1 * args.mscale * math.log(args.rope_factor) + 1.0
            self.softmax_scale = self.softmax_scale * mscale * mscale

        # if attn_impl == "naive":
        #     self.register_buffer("k_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.n_local_heads, self.qk_head_dim), persistent=False)
        #     self.register_buffer("v_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.n_local_heads, self.v_head_dim), persistent=False)
        # else:
        #     self.register_buffer("kv_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.kv_lora_rank), persistent=False)
        #     self.register_buffer("pe_cache", torch.zeros(args.max_batch_size, args.max_seq_len, self.qk_rope_head_dim), persistent=False)
    
    def shape_mask(self, mask, batch_size: int, num_heads: int, seq_len: int):
        if mask is None:
            return None
        if mask.dim() == 4:
            if mask.shape == (batch_size, num_heads, seq_len, seq_len):
                return mask
            else:
                raise ValueError(f"Mask with 4 dims must be [B, H, N, N]")

        if mask.dim() == 2:
            m, n = mask.shape
            # [N, N]
            if (m == seq_len) and (n == seq_len):
                mask = mask.unsqueeze(0).unsqueeze(0)
            else: # [B, N]
                mask = mask.unsqueeze(1).unsqueeze(2)   # [B, 1, 1, N]
            return mask

        if mask.dim() == 3:
            b, m, n = mask.shape
            # [B, N, N]
            if (m == seq_len) and (n == seq_len):
                mask = mask.unsqueeze(1)  # [B, 1, N, N]
                return mask

            # [B, 1, N]
            if (m == 1) and (n == seq_len):
                mask = mask.squeeze(1)
                mask = mask.unsqueeze(1).unsqueeze(2)
                return mask

            # [B, H, N]
            if (m == num_heads) and (n == seq_len):
                mask = mask.unsqueeze(2)
                return mask

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor], output_attentions: bool = False):
        bsz, seqlen, _ = x.size()
        end_pos = start_pos + seqlen
        if self.q_lora_rank == 0:
            q = self.wq(x)
        else:
            q = self.wq_b(self.q_norm(self.wq_a(x)))
        q = q.view(bsz, seqlen, self.n_local_heads, self.qk_head_dim)
        q_nope, q_pe = torch.split(q, [self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        q_pe = apply_rotary_emb(q_pe, freqs_cis)
        kv = self.wkv_a(x)
        kv, k_pe = torch.split(kv, [self.kv_lora_rank, self.qk_rope_head_dim], dim=-1)
        k_pe = apply_rotary_emb(k_pe.unsqueeze(2), freqs_cis)
        if attn_impl == "naive":
            q = torch.cat([q_nope, q_pe], dim=-1)
            kv = self.wkv_b(self.kv_norm(kv))
            kv = kv.view(bsz, seqlen, self.n_local_heads, self.qk_nope_head_dim + self.v_head_dim)
            k_nope, v = torch.split(kv, [self.qk_nope_head_dim, self.v_head_dim], dim=-1)
            k = torch.cat([k_nope, k_pe.expand(-1, -1, self.n_local_heads, -1)], dim=-1)
            scores = torch.einsum("bshd,bthd->bsht", q, k) * self.softmax_scale
        else:
            wkv_b = self.wkv_b.weight if self.wkv_b.scale is None else weight_dequant(self.wkv_b.weight, self.wkv_b.scale, block_size) 
            wkv_b = wkv_b.view(self.n_local_heads, -1, self.kv_lora_rank)
            q_nope = torch.einsum("bshd,hdc->bshc", q_nope, wkv_b[:, :self.qk_nope_head_dim])
            scores = (torch.einsum("bshc,btc->bsht", q_nope, self.kv_norm(kv)) +
                      torch.einsum("bshr,btr->bsht", q_pe, k_pe.squeeze(2))) * self.softmax_scale
        if mask is not None:
            mask = self.shape_mask(mask, bsz, self.n_local_heads, seqlen)
            scores = scores.transpose(1, 2).masked_fill(mask, -1e18)
        scores = scores.softmax(dim=-1)
        if attn_impl == "naive":
            x = torch.matmul(scores, v.transpose(1, 2)).transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        else:
            x = torch.einsum("bsht,btc->bshc", scores, self.kv_cache[:bsz, :end_pos])
            x = torch.einsum("bshc,hdc->bshd", x, wkv_b[:, -self.v_head_dim:])
        x = self.wo(x.flatten(2))
        if output_attentions:
            return x, scores
        return x

class MLP(nn.Module):
    """
    Multi-Layer Perceptron (MLP) used as a feed-forward layer.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int):
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim)
        self.w2 = nn.Linear(inter_dim, dim)
        self.w3 = nn.Linear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.w2(F.silu(self.w1(x)) * self.w3(x))

class Gate(nn.Module):
    """
    Gating mechanism for routing inputs in a mixture-of-experts (MoE) model.

    Attributes:
        dim (int): Dimensionality of input features.
        topk (int): Number of top experts activated for each input.
        n_groups (int): Number of groups for routing.
        topk_groups (int): Number of groups to route inputs to.
        score_func (str): Scoring function ('softmax' or 'sigmoid').
        route_scale (float): Scaling factor for routing weights.
        weight (torch.nn.Parameter): Learnable weights for the gate.
        bias (Optional[torch.nn.Parameter]): Optional bias term for the gate.
    """
    def __init__(self, args):
        """
        Initializes the Gate module.

        Args:
            args (ModelArgs): Model arguments containing gating parameters.
        """
        super().__init__()
        self.dim = args.dim
        self.topk = args.n_activated_experts
        self.n_groups = args.n_expert_groups
        self.topk_groups = args.n_limited_groups
        self.score_func = args.score_func
        self.route_scale = args.route_scale
        self.bias_update_spd = args.bias_update_speed
        self.weight = nn.Parameter(torch.empty(args.n_routed_experts, args.dim))
        self.bias = nn.Parameter(torch.empty(args.n_routed_experts)) # if self.dim == 7168 else None
        self.reset_parameters() 
    def reset_parameters(self):
        nn.init.xavier_uniform_(self.weight, gain=1.0)   # or xavier_normal_
        if self.bias is not None:
            nn.init.zeros_(self.bias)
    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        Forward pass for the gating mechanism.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            Tuple[torch.Tensor, torch.Tensor]: Routing weights and selected expert indices.
        """
        scores = F.linear(x, self.weight)
        if self.score_func == "softmax":
            scores = scores.softmax(dim=-1, dtype=torch.float32)
        else:
            scores = scores.sigmoid()
        original_scores = scores
        if self.bias is not None:
            scores = scores + self.bias
        if self.n_groups > 1:
            scores = scores.view(x.size(0), self.n_groups, -1)
            if self.bias is None:
                group_scores = scores.amax(dim=-1)
            else:
                group_scores = scores.topk(2, dim=-1)[0].sum(dim=-1)
            indices = group_scores.topk(self.topk_groups, dim=-1)[1]
            mask = scores.new_ones(x.size(0), self.n_groups, dtype=bool).scatter_(1, indices, False)
            scores = scores.masked_fill_(mask.unsqueeze(-1), float("-inf")).flatten(1)
        indices = torch.topk(scores, self.topk, dim=-1)[1]
        weights = original_scores.gather(1, indices)
        if self.score_func == "sigmoid":
            weights /= weights.sum(dim=-1, keepdim=True)
        weights *= self.route_scale
        return weights.type_as(x), indices, original_scores
    
    @torch.no_grad()
    def update_bias(self, indices: torch.Tensor):
        """
        indices : (num_tokens_in_step, topk) – expert ids routed this step.
        """
        if indices.numel() == 0:
            return
        util = torch.bincount(indices.flatten(),
                              minlength=self.bias.numel()).float().to(self.bias)
        util  = util / util.sum()                 
        mean  = util.mean()
        self.bias += self.bias_update_spd * (mean - util)


class Expert(nn.Module):
    """
    Expert layer for Mixture-of-Experts (MoE) models.

    Attributes:
        w1 (nn.Module): Linear layer for input-to-hidden transformation.
        w2 (nn.Module): Linear layer for hidden-to-output transformation.
        w3 (nn.Module): Additional linear layer for feature transformation.
    """
    def __init__(self, dim: int, inter_dim: int):
        """
        Initializes the Expert layer.

        Args:
            dim (int): Input and output dimensionality.
            inter_dim (int): Hidden layer dimensionality.
        """
        super().__init__()
        self.w1 = nn.Linear(dim, inter_dim)
        self.w2 = nn.Linear(inter_dim, dim)
        self.w3 = nn.Linear(dim, inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the Expert layer.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after expert computation.
        """
        return self.w2(F.silu(self.w1(x)) * self.w3(x))


class MoE(nn.Module):
    """
    Mixture-of-Experts (MoE) module.

    Attributes:
        dim (int): Dimensionality of input features.
        n_routed_experts (int): Total number of experts in the model.
        n_local_experts (int): Number of experts handled locally in distributed systems.
        n_activated_experts (int): Number of experts activated for each input.
        gate (nn.Module): Gating mechanism to route inputs to experts.
        experts (nn.ModuleList): List of expert modules.
        shared_experts (nn.Module): Shared experts applied to all inputs.
    """
    def __init__(self, args):
        """
        Initializes the MoE module.

        Args:
            args (ModelArgs): Model arguments containing MoE parameters.
        """
        super().__init__()
        self.dim = args.dim
        self.n_routed_experts = args.n_routed_experts
        self.n_local_experts = args.n_routed_experts
        self.n_activated_experts = args.n_activated_experts
        self.experts_start_idx = 0
        self.experts_end_idx = self.experts_start_idx + self.n_local_experts
        self.gate = Gate(args)
        self.experts = nn.ModuleList([Expert(args.dim, args.moe_inter_dim) if self.experts_start_idx <= i < self.experts_end_idx else None
                                      for i in range(self.n_routed_experts)])
        self.shared_experts = MLP(args.dim, args.n_shared_experts * args.moe_inter_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass for the MoE module.

        Args:
            x (torch.Tensor): Input tensor.

        Returns:
            torch.Tensor: Output tensor after expert routing and computation.
        """
        shape = x.size()
        x = x.view(-1, self.dim)
        weights, indices, scores = self.gate(x)
        y = torch.zeros_like(x)
        counts = torch.bincount(indices.flatten(), minlength=self.n_routed_experts).tolist()
        for i in range(self.experts_start_idx, self.experts_end_idx):
            if counts[i] == 0:
                continue
            expert = self.experts[i]
            idx, top = torch.where(indices == i)
            y[idx] += expert(x[idx]) * weights[idx, top, None]
        z = self.shared_experts(x)
        if world_size > 1:
            dist.all_reduce(y)
        return (y + z).view(shape), indices, scores

class EucAttnRes(nn.Module):
    """Euclidean attention-style residual over all accumulated layer outputs.

    The counterpart of LAttnRes (`helm/hypercore/nn/conv/conv_util_layers.py`) for a
    Euclidean model, with one addition: every accumulated output is RMS-normalized
    before it is scored. For a residual site holding weight vector w, over the token
    embedding o_0 and every attn/FFN output o_1..o_l produced so far:

        s_j = <w, RMSNorm(o_j)>,   a = softmax_j(s_j),   out = sum_j a_j * o_j

    The weighted sum is over the RAW outputs — normalization enters only the
    scoring — so the residual is a convex combination of the actual outputs and its
    norm is bounded by the largest of them.

    Two deliberate choices:
      * the normalization is parameter-free. A learnable RMSNorm gain g would give
        <w, g*x_hat> = <w*g, x_hat>, i.e. it is exactly redundant with w.
      * w starts at zeros, so the weights are uniform at initialization, matching
        how LAttnRes zero-initializes its scorer.
    """

    def __init__(self, dim: int, eps: float = 1e-6):
        super().__init__()
        self.dim = dim
        self.eps = eps
        self.weight = nn.Parameter(torch.zeros(dim))

    def forward(self, all_outputs: torch.Tensor) -> torch.Tensor:
        """all_outputs: (B, T, l, dim) -> (B, T, dim)."""
        normed = F.rms_norm(all_outputs, (self.dim,), None, self.eps)
        logits = (normed * self.weight).sum(dim=-1, keepdim=True)          # (B, T, l, 1)
        # the softmax is over l ~ 13 entries; do it in fp32, it costs nothing
        res_weights = F.softmax(logits.float(), dim=-2).to(all_outputs.dtype)
        if hasattr(self, '_analysis_hooks') and self._analysis_hooks:
            if 'res_weights' in self._analysis_hooks:
                self._analysis_hooks['res_weights'](res_weights)
        return (res_weights * all_outputs).sum(dim=-2)


class Block(nn.Module):
    """
    Transformer block combining attention and feed-forward layers.

    Attributes:
        attn (nn.Module): Attention layer (MLA).
        ffn (nn.Module): Feed-forward network (MLP or MoE).
        attn_norm (nn.Module): Layer normalization for attention.
        ffn_norm (nn.Module): Layer normalization for feed-forward network.
    """
    def __init__(self, layer_id: int, args):
        super().__init__()
        self.attn = MLA(args)
        self.ffn = MLP(args.dim, args.inter_dim) if layer_id < args.n_dense_layers else MoE(args)
        self.attn_norm = RMSNorm(args.dim)
        self.ffn_norm = RMSNorm(args.dim)
        # EucAttnRes replaces both additive residuals with a softmax-weighted sum
        # over every output accumulated so far (see EucAttnRes).
        self.attnres = getattr(args, "attnres", False)
        if self.attnres:
            self.res1 = EucAttnRes(args.dim)
            self.res2 = EucAttnRes(args.dim)

    def forward(self, x: torch.Tensor, start_pos: int, freqs_cis: torch.Tensor, mask: Optional[torch.Tensor], output_attentions: bool = False, all_outputs: list | None = None) -> torch.Tensor:
        """all_outputs is the running list of accumulated outputs EucAttnRes reads;
        it is None (and unused) for the default additive residual."""
        if hasattr(self, '_analysis_hooks') and self._analysis_hooks:
            attn_norm_out = self.attn_norm(x)
            if 'attn_norm' in self._analysis_hooks:
                self._analysis_hooks['attn_norm'](attn_norm_out)

            if output_attentions:
                attn_out, attn_weights = self.attn(attn_norm_out, start_pos, freqs_cis, mask, output_attentions=True)
            else:
                attn_out = self.attn(attn_norm_out, start_pos, freqs_cis, mask)
                attn_weights = None
            if 'attn_before_res' in self._analysis_hooks:
                self._analysis_hooks['attn_before_res'](attn_out)

            if self.attnres:
                if 'attn_res_weights' in self._analysis_hooks:
                    self.res1._analysis_hooks = {'res_weights': self._analysis_hooks['attn_res_weights']}
                all_outputs.append(attn_out)
                x = self.res1(torch.stack(all_outputs, dim=-2))
                self.res1._analysis_hooks = {}
            else:
                x = x + attn_out
            if 'attn_res_composed' in self._analysis_hooks:
                self._analysis_hooks['attn_res_composed'](x)

            ffn_norm_out = self.ffn_norm(x)
            if 'ffn_norm' in self._analysis_hooks:
                self._analysis_hooks['ffn_norm'](ffn_norm_out)

            if isinstance(self.ffn, MoE):
                x_ffn, idx, scores = self.ffn(ffn_norm_out)
            else:
                x_ffn = self.ffn(ffn_norm_out)
                idx = None
                scores = None
            if 'ffn_before_res' in self._analysis_hooks:
                self._analysis_hooks['ffn_before_res'](x_ffn)

            if self.attnres:
                if 'ffn_res_weights' in self._analysis_hooks:
                    self.res2._analysis_hooks = {'res_weights': self._analysis_hooks['ffn_res_weights']}
                all_outputs.append(x_ffn)
                x = self.res2(torch.stack(all_outputs, dim=-2))
                self.res2._analysis_hooks = {}
            else:
                x = x + x_ffn
            if 'ffn_res_composed' in self._analysis_hooks:
                self._analysis_hooks['ffn_res_composed'](x)

            return x, idx, scores, attn_weights

        if output_attentions:
            attn_out, attn_weights = self.attn(self.attn_norm(x), start_pos, freqs_cis, mask, output_attentions=True)
        else:
            attn_out = self.attn(self.attn_norm(x), start_pos, freqs_cis, mask)
            attn_weights = None
        if self.attnres:
            all_outputs.append(attn_out)
            x = self.res1(torch.stack(all_outputs, dim=-2))
        else:
            x = x + attn_out
        if isinstance(self.ffn, MoE):
            x_ffn, idx, scores = self.ffn(self.ffn_norm(x))
        else:
            x_ffn = self.ffn(self.ffn_norm(x))
            idx = None
            scores = None
        if self.attnres:
            all_outputs.append(x_ffn)
            x = self.res2(torch.stack(all_outputs, dim=-2))
        else:
            x = x + x_ffn
        return x, idx, scores, attn_weights

class DeepseekV3(nn.Module):
    """
    Transformer model with positional embeddings, multiple layers, and output projection.

    Attributes:
        max_seq_len (int): Maximum sequence length for the transformer.
        embed (nn.Module): Embedding layer for input tokens.
        layers (torch.nn.ModuleList): List of transformer blocks.
        norm (nn.Module): Layer normalization applied after all blocks.
        head (nn.Module): Output projection layer mapping to vocabulary size.
        freqs_cis (torch.Tensor): Precomputed complex exponential values for rotary embeddings.
    """
    def __init__(self, args):
        super().__init__()
        self.max_seq_len = args.max_seq_len
        self.attnres = getattr(args, "attnres", False)
        self.embed = nn.Embedding(args.vocab_size, args.dim)
        self.layers = torch.nn.ModuleList()
        for layer_id in range(args.n_layers):
            self.layers.append(Block(layer_id, args))
        self.norm = RMSNorm(args.dim)
        self.head = nn.Linear(args.dim, args.vocab_size, bias=False)
        self.register_buffer("freqs_cis", precompute_freqs_cis(args), persistent=False)
        context_length = args.max_seq_len
        attn_mask = torch.triu(
            torch.full((context_length, context_length), float("-inf")), diagonal=1
        )
        self.register_buffer("attn_mask", attn_mask.bool())

    def forward(self, tokens: torch.Tensor, start_pos: int = 0, attn_mask: torch.Tensor | None = None, output_attentions: bool = False):
        seqlen = tokens.size(-1)
        h = self.embed(tokens)
        freqs_cis = self.freqs_cis[start_pos:start_pos+seqlen]
        causal = self.attn_mask[:seqlen, :seqlen] 
        if attn_mask is not None:                      # (B, N, N) 
            _attn_mask = causal.unsqueeze(0) | attn_mask
        else:
            _attn_mask = causal

        has_analysis_hooks = hasattr(self, '_analysis_hooks') and self._analysis_hooks

        if has_analysis_hooks:
            if 'embedding' in self._analysis_hooks:
                self._analysis_hooks['embedding'](h)
            for layer_idx, layer in enumerate(self.layers):
                def create_layer_hook(operation_name, _layer_idx=layer_idx):
                    def hook(tensor):
                        hook_name = f'layer_{_layer_idx}_{operation_name}'
                        if hook_name in self._analysis_hooks:
                            self._analysis_hooks[hook_name](tensor)
                    return hook
                layer._analysis_hooks = {
                    'attn_norm': create_layer_hook('attn_norm'),
                    'attn_before_res': create_layer_hook('attn_before_res'),
                    'attn_res_composed': create_layer_hook('attn_res_composed'),
                    'ffn_norm': create_layer_hook('ffn_norm'),
                    'ffn_before_res': create_layer_hook('ffn_before_res'),
                    'ffn_res_composed': create_layer_hook('ffn_res_composed'),
                    'attn_res_weights': create_layer_hook('attn_res_weights'),
                    'ffn_res_weights': create_layer_hook('ffn_res_weights'),
                }

        all_indices, all_scores = [], []
        all_attentions = [] if output_attentions else None
        # slot 0 of the accumulator is the token embedding, then one slot per
        # attn/FFN output; every EucAttnRes site reads the whole list so far.
        all_outputs = [h] if self.attnres else None
        for layer in self.layers:
            h, idx, scr, attn_w = layer(h, start_pos, freqs_cis, _attn_mask,
                                        output_attentions=output_attentions,
                                        all_outputs=all_outputs)
            if idx is not None:
                all_indices.append(idx)
                all_scores.append(scr)
            if output_attentions:
                all_attentions.append(attn_w)
        h = self.norm(h)

        if has_analysis_hooks:
            if 'final_norm' in self._analysis_hooks:
                self._analysis_hooks['final_norm'](h)

        logits = self.head(h)
        assert(not logits.isnan().any())
        assert(not logits.isinf().any())

        if has_analysis_hooks:
            if 'logits' in self._analysis_hooks:
                self._analysis_hooks['logits'](logits)

        if output_attentions:
            return logits.float(), all_attentions
        return logits.float(), all_indices, all_scores

def main():
    """Training entry point.

    The CLI comes from `config/args.py`, and the data pipeline, checkpoint format
    (`StepN.pt`, only the latest kept) and resume logic are the same ones `train.py`
    uses for HELM-D.

    The repo imports are deferred into this function on purpose: the module is also
    imported as a plain model library by `eval.py`.
    """
    from config.args import parser
    from helm.utils.train_util import prepare_data, resolve_resume_path, save_checkpoint_euc

    args = parser.parse_args()

    access_token = os.environ.get("HF_TOKEN")
    tokenizer = AutoTokenizer.from_pretrained("meta-llama/Llama-3.1-8B", token=access_token)
    tokenizer.pad_token = tokenizer.eos_token

    CHECKPOINT_DIR = args.CHECKPOINT_DIR

    print("Initializing training...")
    ddp_kwargs = DistributedDataParallelKwargs(
        find_unused_parameters=args.find_unused_parameters, broadcast_buffers=True
    )
    gradient_accumulation_steps = args.gradient_accumulation_steps
    accelerator = Accelerator(
        gradient_accumulation_steps=gradient_accumulation_steps, kwargs_handlers=[ddp_kwargs]
    )
    set_seed(args.seed, device_specific=True)

    print("Loading model and optimizer...")
    model_args = DeepSeekModelArgs(
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        vocab_size=args.vocab_size,
        dim=args.dim,
        inter_dim=args.inter_dim,
        moe_inter_dim=args.moe_inter_dim,
        n_layers=args.n_layers,
        n_dense_layers=args.n_dense_layers,
        n_heads=args.n_heads,
        n_routed_experts=args.n_routed_experts,
        n_shared_experts=args.n_shared_experts,
        n_activated_experts=args.n_activated_experts,
        n_expert_groups=args.n_expert_groups,
        n_limited_groups=args.n_limited_groups,
        score_func=args.score_func,
        route_scale=args.route_scale,
        bias_update_speed=args.bias_update_speed,
        seq_bal_alpha=args.seq_bal_alpha,
        q_lora_rank=args.q_lora_rank,
        kv_lora_rank=args.kv_lora_rank,
        qk_nope_head_dim=args.qk_nope_head_dim,
        qk_rope_head_dim=args.qk_rope_head_dim,
        v_head_dim=args.v_head_dim,
        original_seq_len=args.original_seq_len,
        rope_theta=float(args.rope_theta),
        rope_factor=float(args.rope_factor),
        beta_fast=args.beta_fast,
        beta_slow=args.beta_slow,
        attnres=args.euc_attnres,
    )
    print(
        f"Config: dim={model_args.dim} inter_dim={model_args.inter_dim} "
        f"moe_inter_dim={model_args.moe_inter_dim} n_heads={model_args.n_heads} "
        f"n_layers={model_args.n_layers} n_dense={model_args.n_dense_layers} "
        f"experts={model_args.n_routed_experts}/{model_args.n_shared_experts}/"
        f"{model_args.n_activated_experts} kv_lora={model_args.kv_lora_rank} "
        f"qk_nope/qk_rope/v={model_args.qk_nope_head_dim}/{model_args.qk_rope_head_dim}/"
        f"{model_args.v_head_dim} lr={args.lr} "
        f"residual={'EucAttnRes' if model_args.attnres else 'additive'}"
    )

    decoder = DeepseekV3(model_args)
    num_params = sum(p.numel() for p in decoder.parameters())
    print(f"Total parameters: {num_params:,}")
    loss_fn = nn.CrossEntropyLoss(ignore_index=-100)

    optimizer = AdamW(decoder.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    train_dataloader = prepare_data(tokenizer, args)
    print("Dataset loaded and DataLoader prepared.")

    num_processes = accelerator.num_processes
    train_dataloader = accelerator.prepare(train_dataloader)
    total_steps = math.ceil(len(train_dataloader) / gradient_accumulation_steps)
    warmup_steps = int(args.warm_up_ratio * total_steps)
    scheduler = get_cosine_schedule_with_warmup(
        optimizer=optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps,
        min_lr_ratio=args.min_lr_ratio,
        num_processes=num_processes,
    )
    print(f"Scheduler prepared: {total_steps} optimizer steps, {warmup_steps} warmup")

    print("Preparing for accelerator...")
    # DDP broadcasts every param and buffer once at construction, and
    # dist._broadcast_coalesced cannot handle complex tensors -- freqs_cis is
    # complex64 -- which aborts prepare() outright with "Invalid scalar type".
    # Both buffers are deterministic constants (RoPE frequencies, causal mask)
    # recomputed identically on every rank, so there is nothing to synchronize.
    torch.nn.parallel.DistributedDataParallel._set_params_and_buffers_to_ignore_for_model(
        decoder, ["freqs_cis", "attn_mask"]
    )
    decoder, scheduler, optimizer = accelerator.prepare(decoder, scheduler, optimizer)

    # With broken CUDA, accelerate silently falls back to CPU and crawls; fail loudly.
    print(f"Device: {accelerator.device} (cuda_available={torch.cuda.is_available()}, "
          f"num_processes={accelerator.num_processes})")
    if accelerator.device.type != "cuda":
        sys.exit(f"accelerator device is {accelerator.device}, not cuda -- this node's GPUs are "
                 "unusable; aborting instead of training on CPU.")

    os.makedirs(CHECKPOINT_DIR, exist_ok=True)

    global_step = 0
    resume_path = resolve_resume_path(args.resume_from, CHECKPOINT_DIR)
    if resume_path is not None:
        print(f"Resuming from checkpoint: {resume_path}")
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        accelerator.unwrap_model(decoder).load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_euc_state_dict"])
        global_step = int(ckpt["global_step"])
        if global_step >= total_steps:
            print(f"Run already complete at global_step={global_step}; nothing to do.")
            return
        skip_batches = global_step * gradient_accumulation_steps
        train_dataloader = accelerator.skip_first_batches(train_dataloader, skip_batches)
        print(f"Resumed at global_step={global_step}; skipping {skip_batches} dataloader batches")
    elif args.resume_from:
        print(f"resume_from={args.resume_from!r} but no checkpoint found; starting fresh")

    writer = None
    if accelerator.is_main_process:
        writer = SummaryWriter(log_dir=args.log_dir)

    decoder.train()
    print("Training started...")

    losses = []
    avg_loss = 0.0
    local_stash = None
    progress_bar = tqdm(range(max(total_steps - global_step, 0)), unit="update")
    # tqdm's rate only reaches the .err progress bar; put it in the .out too, where
    # a pathological s/update is visible without digging.
    t_start = time.time()
    start_step = global_step
    for batch in train_dataloader:
        # skip_first_batches past the end of the data (a resume segment for a run that
        # already finished) yields None; skip those instead of crashing on subscript.
        if batch is None:
            continue
        seq_ids = batch["sequence_id"]
        same_doc = seq_ids.unsqueeze(1) == seq_ids.unsqueeze(2)
        block_mask = ~same_doc
        with accelerator.accumulate(decoder):
            input_ids = batch["input_ids"]
            labels = batch["labels"]
            logits, indices_list, scores_list = decoder(input_ids, attn_mask=block_mask)
            loss = loss_fn(logits.view(-1, logits.size(-1)), labels.view(-1))
            loss_bal = logits.new_tensor(0.0)
            for idx, scr in zip(indices_list, scores_list):
                loss_bal = loss_bal + sequence_balance_loss(scr, idx, model_args.seq_bal_alpha)
            loss = loss + loss_bal
            accelerator.backward(loss)
            avg_loss += loss.item()

            if local_stash is None:
                local_stash = [[] for _ in range(len(indices_list))]
            for layer_id, idx in enumerate(indices_list):
                local_stash[layer_id].append(idx.detach().cpu())

            if accelerator.sync_gradients:
                accelerator.clip_grad_norm_(decoder.parameters(), args.grad_clip)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()

                gathered_loss = accelerator.gather(
                    torch.tensor(avg_loss, device=accelerator.device)
                )
                mean_loss = gathered_loss.mean().item() / accelerator.gradient_accumulation_steps
                avg_loss = 0.0
                losses.append(mean_loss)

                moe_layer_id = 0
                unwrapped_model = accelerator.unwrap_model(decoder)
                for layer in unwrapped_model.layers:
                    if not isinstance(layer.ffn, MoE):
                        continue
                    step_indices = torch.cat(local_stash[moe_layer_id], dim=0)
                    layer.ffn.gate.update_bias(step_indices)
                    if dist.is_initialized() and dist.get_world_size() > 1:
                        dist.broadcast(layer.ffn.gate.bias.data, src=0)
                    moe_layer_id += 1
                local_stash = None

                if accelerator.is_main_process and writer is not None:
                    writer.add_scalar("train/loss", mean_loss, global_step)
                    writer.add_scalar("train/lr", scheduler.get_last_lr()[0], global_step)
                progress_bar.set_postfix({"Batch Loss": f"{mean_loss:.4f}"})

                # mean_loss is gathered across ranks, so every rank sees the same value
                # and all processes exit together without an NCCL hang; exiting here
                # (before the save path) also avoids writing a NaN checkpoint.
                if args.abort_on_nan and not math.isfinite(mean_loss):
                    if accelerator.is_main_process:
                        print(
                            f"Loss is non-finite ({mean_loss}) at global_step={global_step}; "
                            "aborting (--abort_on_nan)."
                        )
                    sys.exit(1)

                global_step += 1
                done = global_step - start_step
                if done in (5, 20, 100):
                    rate = (time.time() - t_start) / done
                    print(f"[throughput] {done} updates in {time.time() - t_start:.1f}s "
                          f"= {rate:.2f} s/update (projected {rate * total_steps / 3600:.1f} h "
                          f"for {total_steps} steps)", flush=True)
                if global_step == 100 or (
                    args.save_every_steps > 0 and global_step % args.save_every_steps == 0
                ):
                    save_checkpoint_euc(
                        accelerator, decoder, optimizer, scheduler, CHECKPOINT_DIR, global_step
                    )
                    accelerator.wait_for_everyone()
                progress_bar.update(1)

    save_checkpoint_euc(accelerator, decoder, optimizer, scheduler, CHECKPOINT_DIR, global_step)
    if accelerator.is_main_process and losses:
        print(f"Final mean loss over last 20 logged steps: {np.mean(losses[-20:]):.4f}")


if __name__ == "__main__":
    main()

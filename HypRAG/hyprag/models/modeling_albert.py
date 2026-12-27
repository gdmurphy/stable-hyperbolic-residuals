"""Hyperbolic (Lorentz) ALBert: the Stage 1 MLM model and its GLUE sequence-classification variant.

Slimmed from ``src/contrastors/models/encoder/modeling_albert.py`` of hyprag-attnres. Only the
configuration the published Stage 1 models use is implemented (rotary positions, LayerNorm,
concatenated heads, CLS pooling, LResNet or TangentAttnRes residuals). Module and attribute
names are unchanged, so the state dicts of the published checkpoints load strictly.
"""
import math
from dataclasses import dataclass
from functools import partial
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from transformers import PreTrainedModel
from transformers.activations import ACT2FN
from transformers.modeling_outputs import ModelOutput
from transformers.models.bert.modeling_bert import BertForPreTrainingOutput

from .. import hyplib as hnn
from ..hyplib import Lorentz, LorentzActivation, LorentzFeedForward
from .configuration_albert import ATTN_IMPLEMENTATIONS, ALBertConfig


@dataclass
class ALBertOutput(ModelOutput):
    last_hidden_state: torch.FloatTensor = None
    pooler_output: torch.FloatTensor = None
    hidden_states: Optional[Tuple[torch.FloatTensor, ...]] = None
    manifold: Optional[Lorentz] = None
    info: Optional[dict] = None


@dataclass
class ALBertForPreTrainingOutput(BertForPreTrainingOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    info: Optional[dict] = None


def check_supported_config(config):
    """Reject settings whose code paths were removed from this reproduction package."""
    expected = {
        "use_rotary_embeddings": True,
        "norm_layer": "layer_norm",
        "pooling": "cls",
        "attn_heads_concat": True,
        "query_key_norm": False,
        "trainable_curvature": False,
    }
    for key, want in expected.items():
        got = getattr(config, key, None)
        if got != want:
            raise ValueError(f"{key}={got!r} is not supported by this package (expected {want!r})")
    if config.attn_implementation not in ATTN_IMPLEMENTATIONS:
        raise ValueError(
            f"attn_implementation={config.attn_implementation!r}; expected one of {ATTN_IMPLEMENTATIONS}"
        )


class ALBertPreTrainedModel(PreTrainedModel):
    config_class = ALBertConfig
    base_model_prefix = "model"
    supports_gradient_checkpointing = True
    loss_type = "ForMaskedLM"

    def __init__(self, config, *inputs, **kwargs):
        super().__init__(config)
        if not isinstance(config, ALBertConfig):
            raise ValueError(f"{self.__class__.__name__} expects an ALBertConfig, got {type(config).__name__}")
        check_supported_config(config)
        self.config = config

    def _set_gradient_checkpointing(self, module, value=False):
        if isinstance(module, ALBertModel):
            module.gradient_checkpointing = value


def _init_weights(module, initializer_range=0.02):
    # Every nn.Linear (including those inside the Lorentz layers, whose own xavier init this
    # overrides) and every embedding is drawn from N(0, initializer_range).
    if isinstance(module, nn.Linear):
        nn.init.normal_(module.weight, std=initializer_range)
        if module.bias is not None:
            nn.init.zeros_(module.bias)
    elif isinstance(module, hnn.TangentAttnRes):
        # Module.apply visits children first, so this runs after the scorer's nn.Linear was
        # initialized above and restores the intended uniform residual attention.
        module.reset_parameters()
    elif isinstance(module, nn.Embedding):
        nn.init.normal_(module.weight, std=initializer_range)
        if module.padding_idx is not None:
            nn.init.zeros_(module.weight[module.padding_idx])


class CLSPooler(nn.Module):
    def __init__(self, *args, **kwargs):
        super().__init__()

    def forward(self, hidden_states, input_ids=None, attention_mask=None):
        return hidden_states[:, 0]


class ALBertRotaryEmbedding(nn.Module):
    """Rotary embedding over the (even part of the) spatial head coordinates."""

    def __init__(self, config, device=None):
        super().__init__()
        self.max_seq_len_cached = config.max_position_embeddings
        self.original_max_seq_len = config.max_position_embeddings
        self.attention_scaling = 1.0
        self.head_space_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads) - 1
        self.rope_dim = self.head_space_dim - (self.head_space_dim % 2)  # must be even
        self.config = config

        inv_freq = self.rope_init(self.max_seq_len_cached, self.rope_dim, base=config.rope_theta)
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self.original_inv_freq = self.inv_freq

    def rope_init(self, max_seq_len, dim, base=10000.0):
        return 1.0 / (base ** (torch.arange(0, dim, 2) / dim))

    @torch.no_grad()
    def forward(self, x, position_ids):
        inv_freq_expanded = self.inv_freq[None, :, None].float().expand(position_ids.shape[0], -1, 1).to(x.device)
        position_ids_expanded = position_ids[:, None, :].float()
        device_type = x.device.type if isinstance(x.device.type, str) and x.device.type != "mps" else "cpu"
        with torch.autocast(device_type=device_type, enabled=False):  # Force float32
            freqs = (inv_freq_expanded.float() @ position_ids_expanded.float()).transpose(1, 2)
            emb = torch.cat((freqs, freqs), dim=-1)
            cos = emb.cos() * self.attention_scaling
            sin = emb.sin() * self.attention_scaling
        return cos.to(dtype=x.dtype), sin.to(dtype=x.dtype), self.rope_dim


def apply_rotary_pos_emb(x, cos, sin, rope_dim, unsqueeze_dim=1):
    """Rotate the first ``rope_dim`` channels of x pairwise; pass the rest through unchanged."""
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    x_rot = x[..., :rope_dim]
    x_pass = x[..., rope_dim:]  # possibly 1 channel if original dim was odd

    x1 = x_rot[..., 0::2]
    x2 = x_rot[..., 1::2]
    x_rot_out_even = x1 * cos[..., 0::2] - x2 * sin[..., 0::2]
    x_rot_out_odd = x1 * sin[..., 0::2] + x2 * cos[..., 0::2]

    x_rot_out = torch.empty_like(x_rot)
    x_rot_out[..., 0::2] = x_rot_out_even
    x_rot_out[..., 1::2] = x_rot_out_odd

    if x_pass.numel() == 0:
        return x_rot_out
    return torch.cat([x_rot_out, x_pass], dim=-1)


class ALBertEmbeddings(nn.Module):
    def __init__(self, config, manifold: Lorentz = None):
        super().__init__()
        self.config = config
        self.manifold = manifold or Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.word_embeddings = nn.Embedding(config.vocab_size, config.hidden_size - 1, padding_idx=config.pad_token_id)
        self.pad_token_id = config.pad_token_id
        # Present in every checkpoint (BERT's type_vocab_size=2); Stage 1 only ever feeds segment 0.
        self.type_vocab_size = getattr(config, "type_vocab_size", 0)
        if self.type_vocab_size > 0:
            self.token_type_embeddings = nn.Embedding(config.type_vocab_size, config.hidden_size - 1)

    def forward(self, input_ids, position_ids=None, token_type_ids=None):
        seqlen = input_ids.size(1)
        embeddings = self.word_embeddings(input_ids)
        if self.type_vocab_size > 0:
            if token_type_ids is None:
                token_type_ids = torch.zeros(seqlen, dtype=torch.long, device=input_ids.device)
            embeddings = embeddings + self.token_type_embeddings(token_type_ids)
        # Add the time-like coordinate.
        return self.manifold.add_time(embeddings)


def _lorentz_normalize(manifold, ave):
    """Project a weighted sum of Lorentz points back onto the hyperboloid."""
    denom = (-manifold.l_inner(ave, ave, dim=-1, keep_dim=True)).abs().clamp_min(1e-6).sqrt()
    return manifold.c.sqrt() * ave / denom


def flash_attn_forward(module, manifold, query_states, key_states, value_states, attention_mask, training=False):
    """Lorentz attention through FlashAttention-2 (the implementation the models were trained with).

    Negating the query's time coordinate turns the Euclidean dot product into the Lorentz inner
    product, so softmax(<q, k>_L / sqrt(D)) V is computed by an ordinary attention kernel and
    then re-projected onto the manifold. Inputs are [B, H, S, D]; the output is [B, S, H, D].
    """
    from transformers.integrations.flash_attention import flash_attention_forward

    query_states.narrow(-1, 0, 1).mul_(-1)
    # FlashAttention only takes half-precision inputs.
    if (
        query_states.dtype not in (torch.float16, torch.bfloat16)
        or key_states.dtype not in (torch.float16, torch.bfloat16)
        or value_states.dtype not in (torch.float16, torch.bfloat16)
    ):
        query_states = query_states.to(torch.bfloat16)
        key_states = key_states.to(torch.bfloat16)
        value_states = value_states.to(torch.bfloat16)

    attn_output, _ = flash_attention_forward(
        module,
        query_states,
        key_states,
        value_states,
        causal=False,
        dropout_p=0.0,
        training=training,
        attention_mask=attention_mask,
    )
    return _lorentz_normalize(manifold, attn_output)


def sdpa_attn_forward(module, manifold, query_states, key_states, value_states, attention_mask, training=False):
    """The same Lorentz attention through torch's scaled_dot_product_attention (any device).

    Mathematically identical to ``flash_attn_forward`` (same 1/sqrt(D) scale, same mask
    semantics for the key positions); results differ from FlashAttention only by kernel
    rounding. On CUDA the inputs are cast to BF16 exactly as the flash path does.
    """
    query_states.narrow(-1, 0, 1).mul_(-1)
    if query_states.is_cuda and query_states.dtype not in (torch.float16, torch.bfloat16):
        query_states = query_states.to(torch.bfloat16)
        key_states = key_states.to(torch.bfloat16)
        value_states = value_states.to(torch.bfloat16)

    mask = None
    if attention_mask is not None:  # [B, S] with 1 = keep
        mask = attention_mask.bool()[:, None, None, :]
    attn_output = F.scaled_dot_product_attention(
        query_states, key_states, value_states, attn_mask=mask, dropout_p=0.0, is_causal=False
    )
    attn_output = attn_output.transpose(1, 2)  # [B, S, H, D]
    if mask is not None:
        # FlashAttention's unpad/pad path returns zeros at padded query positions; match it.
        attn_output = attn_output * attention_mask.to(attn_output.dtype)[:, :, None, None]
    return _lorentz_normalize(manifold, attn_output)


ATTN_INTERFACES = {
    "flash_attention_2": flash_attn_forward,
    "sdpa": sdpa_attn_forward,
}


def prepare_padding_mask(attention_mask):
    """Return a [batch, seq] 0/1 int32 padding mask, or None when every position is valid.

    None selects the mask-free path, which is what every (unpadded) Stage 1 batch takes.
    """
    if attention_mask is None:
        return None
    if attention_mask.dim() != 2:
        raise ValueError(f"expected a [batch, seq] padding mask; got shape {tuple(attention_mask.shape)}")
    if attention_mask.dtype != torch.bool:
        attention_mask = attention_mask != 0
    if bool(attention_mask.all()):
        return None
    return attention_mask.to(torch.int32)


class LorentzLinear(nn.Module):
    """Lorentz linear layer producing ``out_features`` coordinates (time included)."""

    def __init__(self, manifold: Lorentz, in_features, out_features, bias=True, eps=1e-8):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.eps = eps
        self.bias = bias
        self.linear = nn.Linear(self.in_features, self.out_features - 1, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight, gain=math.sqrt(2))
        if self.bias:
            nn.init.constant_(self.linear.bias, 0)

    def forward(self, x):
        x_space = self.linear(x)
        x_time = ((x_space**2).sum(dim=-1, keepdims=True) + self.manifold.c).clamp_min(self.eps).sqrt()
        return torch.cat([x_time, x_space], dim=-1)


class LorentzMultiHeadLinear(nn.Module):
    def __init__(self, manifold: Lorentz, in_features, out_features, num_heads, bias=True, eps=1e-8):
        super().__init__()
        self.manifold = manifold
        self.in_features = in_features
        self.out_features = out_features
        self.num_heads = num_heads
        self.eps = eps
        self.bias = bias
        self.linear = nn.Linear(self.in_features, (self.out_features - 1) * self.num_heads, bias=bias)
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.linear.weight, gain=math.sqrt(2))
        if self.bias:
            nn.init.constant_(self.linear.bias, 0)

    def forward(self, x, position_embeddings=None):
        x_space = self.linear(x).view(*x.shape[:-1], self.num_heads, self.out_features - 1)
        if position_embeddings is not None:
            cos, sin, rope_dim = position_embeddings
            x_space = apply_rotary_pos_emb(x_space, cos, sin, rope_dim, unsqueeze_dim=-2)
        return self.manifold.add_time(x_space)


class ALBertMultiheadAttention(nn.Module):
    def __init__(self, config, layer_idx: int, manifold: Lorentz = None):
        super().__init__()
        self.config = config
        self.manifold = manifold or Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)
        self.scaling = self.head_dim ** -0.5
        self.is_causal = False
        self.attn_implementation = config.attn_implementation
        self.layer_idx = layer_idx

        self.q_proj = LorentzMultiHeadLinear(
            self.manifold, config.hidden_size, self.head_dim, config.num_attention_heads, bias=config.attention_bias
        )
        self.k_proj = LorentzMultiHeadLinear(
            self.manifold, config.hidden_size, self.head_dim, config.num_attention_heads, bias=config.attention_bias
        )
        self.v_proj = LorentzMultiHeadLinear(
            self.manifold, config.hidden_size, self.head_dim, config.num_attention_heads, bias=config.attention_bias
        )
        self.concat_proj = nn.Linear(self.head_dim * config.num_attention_heads, config.hidden_size - 1)

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None):
        input_shape = hidden_states.shape[:-1]

        query_states = self.q_proj(hidden_states, position_embeddings).transpose(1, 2)
        key_states = self.k_proj(hidden_states, position_embeddings).transpose(1, 2)
        value_states = self.v_proj(hidden_states).transpose(1, 2)

        attn_interface = ATTN_INTERFACES[self.config.attn_implementation]
        attn_output = attn_interface(
            self, self.manifold, query_states, key_states, value_states, attention_mask, self.training
        )

        attn_output_flat = attn_output.reshape(*input_shape, -1)
        concat_proj = self.concat_proj
        if concat_proj.weight.dtype != attn_output_flat.dtype:
            concat_proj = concat_proj.to(dtype=attn_output_flat.dtype)
        attn_output_space = concat_proj(attn_output_flat)
        return self.manifold.add_time(attn_output_space)


class ALBertEncoderLayer(nn.Module):
    def __init__(self, config, layer_idx: int, manifold=None):
        super().__init__()
        self.config = config
        self.manifold = manifold or Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.head_dim = getattr(config, "head_dim", config.hidden_size // config.num_attention_heads)

        self.self_attn = ALBertMultiheadAttention(config, layer_idx, manifold=self.manifold)
        self.input_norm = hnn.LorentzLayerNorm(self.manifold, config.hidden_size - 1)
        self.mlp = LorentzFeedForward(self.manifold, config.hidden_size, config.hidden_size * 4)
        self.post_attention_norm = hnn.LorentzLayerNorm(self.manifold, config.hidden_size - 1)

        self.residual_type = config.residual_type
        # TangentAttnRes replaces the pairwise residual with an aggregate over every earlier
        # attn/mlp output (and the token embedding), read from a running list of tangent vectors.
        self.accumulates_outputs = self.residual_type == "tangent_attn_res"
        if self.residual_type == "tangent_attn_res":
            self.residual_add = hnn.TangentAttnRes(self.manifold, config.hidden_size - 1)
            self.post_mlp_residual_add = hnn.TangentAttnRes(self.manifold, config.hidden_size - 1)
        elif self.residual_type == "lresnet":
            scale = 4.0 * math.sqrt(config.hidden_size)
            self.residual_add = hnn.LResNet(self.manifold, scale=scale)
            self.post_mlp_residual_add = hnn.LResNet(self.manifold, scale=scale)
        else:
            raise ValueError(f"Unsupported residual_type={self.residual_type!r}")

        self.output_norm = hnn.LorentzLayerNorm(self.manifold, config.hidden_size - 1)

    def _push(self, all_outputs, hidden_states):
        """Map a block output to the origin tangent space once and record it."""
        all_outputs.append(self.residual_add.to_tangent(hidden_states))

    def forward(self, hidden_states, attention_mask=None, position_embeddings=None, all_outputs=None):
        residual = hidden_states
        hidden_states = self.input_norm(hidden_states)
        hidden_states = self.self_attn(
            hidden_states, attention_mask=attention_mask, position_embeddings=position_embeddings
        )
        if self.accumulates_outputs:
            self._push(all_outputs, hidden_states)
            hidden_states = self.residual_add(torch.stack(all_outputs, dim=-2), len(all_outputs))
        else:
            hidden_states = self.residual_add(residual, hidden_states)

        residual = hidden_states
        hidden_states = self.post_attention_norm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        if self.accumulates_outputs:
            self._push(all_outputs, hidden_states)
            hidden_states = self.post_mlp_residual_add(torch.stack(all_outputs, dim=-2), len(all_outputs))
        else:
            hidden_states = self.post_mlp_residual_add(residual, hidden_states)

        return self.output_norm(hidden_states)


class ALBertModel(ALBertPreTrainedModel):
    def __init__(self, config: ALBertConfig, manifold: Lorentz = None, add_pooling_layer=True):
        super().__init__(config)
        self.manifold = manifold or Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.embeddings = ALBertEmbeddings(config, manifold=self.manifold)

        # NB: the manifold is passed positionally into ``layer_idx`` here, exactly as in the
        # code that trained the published models, so each layer builds its own (identical,
        # frozen, curvature-1) manifold. Changing this would change the state-dict keys.
        self.layers = nn.ModuleList(
            [ALBertEncoderLayer(config, self.manifold) for _ in range(config.num_hidden_layers)]
        )

        self.final_proj = LorentzLinear(self.manifold, config.hidden_size, config.hidden_size)
        self.final_norm = hnn.LorentzLayerNorm(self.manifold, config.hidden_size - 1)
        self.rotary_emb = ALBertRotaryEmbedding(config)
        self.pooling = config.pooling
        self.pooler = CLSPooler(config, self.manifold) if add_pooling_layer else None
        self.grad_checkpointing = getattr(config, "gradient_checkpointing", False)

    def forward(self, input_ids, position_ids=None, token_type_ids=None, attention_mask=None):
        if position_ids is None:
            seqlen = input_ids.size(1)
            position_ids = torch.arange(seqlen, dtype=torch.long, device=input_ids.device)
            position_ids = position_ids.unsqueeze(0).expand_as(input_ids)  # (bsz, seq_len)
            if self.config.pad_token_id is not None and self.config.pad_token_id > 0:
                raise ValueError("pad_token_id > 0 position ids are not supported")

        hidden_states = self.embeddings(input_ids, position_ids=position_ids, token_type_ids=token_type_ids)
        attention_mask = prepare_padding_mask(attention_mask)
        position_embeddings = self.rotary_emb(hidden_states, position_ids)

        # TangentAttnRes blocks read/write a running list of tangent vectors seeded with the
        # mapped token embedding. The list is mutated in place, so gradient checkpointing (which
        # would re-append on recompute) is bypassed for that residual type.
        use_attn_res = self.config.residual_type == "tangent_attn_res"
        all_outputs = [self.layers[0].residual_add.to_tangent(hidden_states)] if use_attn_res else None

        for block in self.layers:
            if self.grad_checkpointing and self.training and not use_attn_res:
                hidden_states = checkpoint(
                    block, hidden_states, attention_mask, position_embeddings, use_reentrant=False
                )
            else:
                hidden_states = block(hidden_states, attention_mask, position_embeddings, all_outputs=all_outputs)

        hidden_states = self.final_proj(hidden_states)
        hidden_states = self.final_norm(hidden_states)
        pooled_output = self.pooler(hidden_states) if self.pooler is not None else None

        info = {}
        with torch.no_grad():
            hyp_time = hidden_states[..., 0].detach()
            info["hyperbolic_time"] = hyp_time.mean()
            info["hyperbolic_time_std"] = hyp_time.std()
            info["curvature"] = self.manifold.k.detach()

        return ALBertOutput(
            last_hidden_state=hidden_states,
            pooler_output=pooled_output,
            hidden_states=hidden_states,
            manifold=self.manifold,
            info=info,
        )


class ALBertPredictionHeads(nn.Module):
    def __init__(self, config, manifold=None):
        super().__init__()
        self.config = config
        self.manifold = manifold or Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.dense = LorentzLinear(self.manifold, config.hidden_size, config.hidden_size, bias=config.classifier_bias)
        self.act_fn = ACT2FN[config.classifier_activation]
        self.act = LorentzActivation(self.manifold, self.act_fn)
        self.norm = hnn.LorentzLayerNorm(self.manifold, config.hidden_size - 1)

    def forward(self, hidden_states):
        return self.norm(self.act(self.dense(hidden_states)))


class LorentzMLR(nn.Module):
    """Lorentz multinomial logistic regression: signed distances to ``num_classes`` hyperplanes."""

    def __init__(self, manifold: Lorentz, num_features: int, num_classes: int):
        super().__init__()
        self.manifold = manifold
        self.a = torch.nn.Parameter(torch.zeros(num_classes,))
        self.z = torch.nn.Parameter(F.pad(torch.zeros(num_classes, num_features - 2), pad=(1, 0), value=1))
        self.init_weights()

    def forward(self, x):
        sqrt_mK = 1 / self.manifold.k.sqrt()
        norm_z = torch.norm(self.z, dim=-1)
        scaled_a = sqrt_mK * self.a
        sinh_a = torch.sinh(scaled_a)
        cosh_a = torch.cosh(scaled_a)
        w_t = sinh_a * norm_z

        # ||cosh(a) z||^2 - ||sinh(a) z||^2 = ||z||^2, so the hyperplane-normal norm is ||z||.
        # The floor only covers the degenerate z == 0 case.
        beta = norm_z.clamp_min(1e-6)
        alpha = -w_t * x.narrow(-1, 0, 1) + (cosh_a * torch.inner(x.narrow(-1, 1, x.shape[-1] - 1), self.z))

        d = self.manifold.k.sqrt() * torch.abs(torch.asinh(sqrt_mK * alpha / beta))  # distance to hyperplane
        return torch.sign(alpha) * beta * d

    def init_weights(self):
        stdv = 1.0 / math.sqrt(self.z.size(1))
        nn.init.uniform_(self.z, -stdv, stdv)
        nn.init.uniform_(self.a, -stdv, stdv)


class ALBertForPreTraining(ALBertPreTrainedModel):
    """Stage 1 masked-language model: ALBertModel -> Lorentz transform -> LorentzMLR over the vocabulary."""

    _tied_weights_keys = []

    def __init__(self, config: ALBertConfig):
        super().__init__(config)
        self.config = config
        self.manifold = Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.model = ALBertModel(
            config, manifold=self.manifold, add_pooling_layer=getattr(config, "add_pooling_layer", False)
        )
        self.head = ALBertPredictionHeads(config, manifold=self.manifold)
        self.decoder = LorentzMLR(self.manifold, config.hidden_size, config.vocab_size)

        self.apply(partial(_init_weights, initializer_range=config.initializer_range))

        if config.tie_word_embeddings:
            self.tie_weights()

        self.sparse_prediction = self.config.sparse_prediction
        self.sparse_pred_ignore_index = self.config.sparse_pred_ignore_index
        self.loss_type = "ForMaskedLM"

    def tie_weights(self):
        # Registers the embedding matrix as ``decoder.weight``. LorentzMLR classifies with its
        # own (a, z) hyperplanes and never reads ``decoder.weight``, so this tie does not share
        # any computation; it is kept because it is part of the published state dicts.
        self._tied_weights_keys.append("model.embeddings.word_embeddings.weight")
        self._tied_weights_keys.append("decoder.weight")
        self.decoder.weight = self.model.embeddings.word_embeddings.weight

    def forward(
        self, input_ids, position_ids=None, token_type_ids=None, attention_mask=None, labels=None, return_dict=True
    ):
        outputs = self.model(
            input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask.bool() if attention_mask is not None else None,
        )
        last_hidden_state = outputs[0]

        if self.sparse_prediction and labels is not None:
            labels = labels.view(-1)
            last_hidden_state = last_hidden_state.view(labels.shape[0], -1)
            mask_tokens = labels != self.sparse_pred_ignore_index
            last_hidden_state = last_hidden_state[mask_tokens]
            labels = labels[mask_tokens]

        logits = self.decoder(self.head(last_hidden_state))

        loss = None
        if labels is not None:
            loss = self.loss_function(logits, labels, vocab_size=self.config.vocab_size)

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return ALBertForPreTrainingOutput(loss=loss, logits=logits, info=outputs.info)


@dataclass
class ALBertForSequenceClassificationOutput(ModelOutput):
    loss: Optional[torch.FloatTensor] = None
    logits: Optional[torch.FloatTensor] = None
    info: Optional[dict] = None


class ALBertClassificationHead(nn.Module):
    """[CLS] point -> Lorentz transform -> Lorentz MLR with ``num_labels`` hyperplanes.

    The Stage 1 MLM head with the vocabulary replaced by the labels, freshly initialised
    (Stage 1 has no next-sentence objective, so there is no pretrained pooler to inherit).
    """

    def __init__(self, config, manifold=None):
        super().__init__()
        self.config = config
        self.manifold = manifold or Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.transform = ALBertPredictionHeads(config, manifold=self.manifold)
        self.mlr = LorentzMLR(self.manifold, config.hidden_size, config.num_labels)

    def forward(self, pooled_output):
        return self.mlr(self.transform(pooled_output))


class ALBertForSequenceClassification(ALBertPreTrainedModel):
    """ALBertModel trunk with a hyperbolic classification/regression head on the [CLS] point.

    Loads Stage 1 exports: the trunk sits under the same ``model.`` prefix, the MLM ``head.*`` /
    ``decoder.*`` tensors are ignored, and ``classifier.*`` is new. ``config.problem_type``
    ("regression" for STS-B, else single-label classification) selects the loss, computed in FP32.
    """

    def __init__(self, config: ALBertConfig):
        super().__init__(config)
        self.config = config
        self.num_labels = config.num_labels
        self.manifold = Lorentz(config.curvature_init, learnable=config.trainable_curvature)
        self.model = ALBertModel(config, manifold=self.manifold, add_pooling_layer=False)
        self.classifier = ALBertClassificationHead(config, manifold=self.manifold)
        self.apply(partial(_init_weights, initializer_range=config.initializer_range))

    @property
    def is_regression(self):
        return self.config.problem_type == "regression" or self.num_labels == 1

    def forward(
        self, input_ids, attention_mask=None, token_type_ids=None, position_ids=None, labels=None, return_dict=True
    ):
        outputs = self.model(
            input_ids,
            position_ids=position_ids,
            token_type_ids=token_type_ids,
            attention_mask=attention_mask.bool() if attention_mask is not None else None,
        )
        pooled_output = outputs.last_hidden_state[:, 0]  # [CLS] comes first with the BERT tokenizer
        logits = self.classifier(pooled_output)

        loss = None
        if labels is not None:
            if self.is_regression:
                loss = F.mse_loss(logits.squeeze(-1).float(), labels.float())
            else:
                loss = F.cross_entropy(logits.float().view(-1, self.num_labels), labels.view(-1))

        if not return_dict:
            output = (logits,)
            return ((loss,) + output) if loss is not None else output
        return ALBertForSequenceClassificationOutput(loss=loss, logits=logits, info=outputs.info)

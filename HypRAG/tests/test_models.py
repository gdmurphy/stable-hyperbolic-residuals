"""CPU tests of the model code on tiny configurations (no checkpoints or GPU needed)."""
import pytest
import torch

from hyprag.models import ALBertConfig, ALBertForPreTraining, ALBertForSequenceClassification


def tiny_config(residual_type, **overrides):
    values = dict(
        vocab_size=97,
        hidden_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        intermediate_size=256,
        max_position_embeddings=32,
        residual_type=residual_type,
        attn_implementation="sdpa",
        pad_token_id=0,
    )
    values.update(overrides)
    return ALBertConfig(**values)


@pytest.mark.parametrize("residual_type", ["lresnet", "tangent_attn_res"])
def test_mlm_forward_backward_is_finite(residual_type):
    torch.manual_seed(0)
    model = ALBertForPreTraining(tiny_config(residual_type))
    input_ids = torch.randint(1, 97, (2, 16))
    labels = torch.full_like(input_ids, -100)
    labels[:, ::3] = input_ids[:, ::3]
    out = model(input_ids=input_ids, labels=labels)
    assert out.logits.shape == (2, 16, 97)
    assert torch.isfinite(out.loss)
    out.loss.backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


@pytest.mark.parametrize("residual_type", ["lresnet", "tangent_attn_res"])
def test_hidden_states_lie_on_the_hyperboloid(residual_type):
    torch.manual_seed(0)
    model = ALBertForPreTraining(tiny_config(residual_type)).eval()
    with torch.no_grad():
        h = model.model(torch.randint(1, 97, (2, 16))).last_hidden_state.double()
    # -x0^2 + ||x_space||^2 = -c with c = 1
    assert torch.allclose(-h[..., 0] ** 2 + (h[..., 1:] ** 2).sum(-1), torch.full(h.shape[:-1], -1.0, dtype=h.dtype), atol=1e-3)


def test_tangent_attn_res_starts_uniform():
    model = ALBertForPreTraining(tiny_config("tangent_attn_res"))
    for layer in model.model.layers:
        for module in (layer.residual_add, layer.post_mlp_residual_add):
            assert torch.count_nonzero(module.weight.weight) == 0
            assert torch.count_nonzero(module.weight.bias) == 0


def test_initializer_range_sets_linear_std():
    torch.manual_seed(0)
    model = ALBertForPreTraining(tiny_config("lresnet", hidden_size=256, initializer_range=0.01))
    weight = model.model.layers[0].mlp.w1.linear.weight
    assert abs(weight.std().item() - 0.01) < 1e-3


def test_state_dict_key_layout():
    """Parameter names the published checkpoints rely on."""
    lres = ALBertForPreTraining(tiny_config("lresnet")).state_dict()
    tar = ALBertForPreTraining(tiny_config("tangent_attn_res")).state_dict()
    for keys in (lres, tar):
        assert "model.embeddings.word_embeddings.weight" in keys
        assert "model.embeddings.token_type_embeddings.weight" in keys
        assert "model.layers.0.self_attn.q_proj.linear.weight" in keys
        assert "model.layers.0.mlp.w1.linear.weight" in keys
        assert "model.layers.0.manifold.k" in keys and "model.layers.0.manifold.c" in keys
        assert "decoder.z" in keys and "decoder.a" in keys and "decoder.weight" in keys
    assert "model.layers.0.residual_add.w_y" in lres
    assert "model.layers.0.residual_add.weight.weight" in tar


def test_classification_head_loads_trunk_from_pretraining_state():
    pre = ALBertForPreTraining(tiny_config("tangent_attn_res"))
    config = tiny_config("tangent_attn_res", num_labels=3)
    clf = ALBertForSequenceClassification(config)
    result = clf.load_state_dict(pre.state_dict(), strict=False)
    assert all(k.startswith("classifier.") for k in result.missing_keys)
    assert all(k.startswith(("head.", "decoder.")) for k in result.unexpected_keys)
    input_ids = torch.randint(1, 97, (2, 12))
    mask = torch.ones_like(input_ids)
    mask[1, 8:] = 0
    out = clf(input_ids=input_ids, attention_mask=mask, labels=torch.tensor([0, 2]))
    assert out.logits.shape == (2, 3) and torch.isfinite(out.loss)


def test_padding_does_not_change_the_cls_output():
    torch.manual_seed(0)
    clf = ALBertForSequenceClassification(tiny_config("lresnet", num_labels=2)).eval()
    ids = torch.randint(1, 97, (1, 8))
    padded = torch.cat([ids, torch.zeros(1, 4, dtype=torch.long)], dim=1)
    mask = torch.cat([torch.ones(1, 8), torch.zeros(1, 4)], dim=1).long()
    with torch.no_grad():
        a = clf(input_ids=ids).logits
        b = clf(input_ids=padded, attention_mask=mask).logits
    assert torch.allclose(a, b, atol=1e-5)


def test_unsupported_settings_are_rejected():
    with pytest.raises(ValueError):
        tiny_config("attn_res")
    with pytest.raises(ValueError):
        ALBertForPreTraining(tiny_config("lresnet", norm_layer="rms_norm"))

"""Sanity-check the environment and all four residual variants on a tiny model.

    python scripts/check_env.py

For each of LResNet, LAttnRes, TangentRes and TangentAttnRes this builds a 2-layer
model, checks that the encoder output lies on the hyperboloid, that gradients reach the
first layer, and that the pre-trained weights load into the GLUE classifier with no
encoder key mismatch. Runs on the GPU if one is visible, else on the CPU. Prints
"ALL OK" on success.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import importlib

for mod in ["numpy", "scipy", "sklearn", "h5py", "nltk", "datasets", "geoopt", "dllogger", "boto3", "torch"]:
    importlib.import_module(mod)

import torch
import modeling

VARIANTS = {
    "LResNet": {},
    "LAttnRes": {"use_lattn_residual": True},
    "TangentRes": {"use_tangent_residual": True},
    "TangentAttnRes": {"use_tangent_attn_residual": True},
}

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"torch {torch.__version__}  device {dev}"
      + (f" ({torch.cuda.get_device_name(0)}, {torch.cuda.device_count()} visible)" if dev.type == "cuda" else ""))

torch.manual_seed(0)
B, T, V = 3, 8, 64
for name, flags in VARIANTS.items():
    def make_config():
        cfg = modeling.BertConfig(vocab_size_or_config_json_file=V, hidden_size=64, num_hidden_layers=2,
                                  num_attention_heads=4, intermediate_size=128, max_position_embeddings=16,
                                  type_vocab_size=2, output_all_encoded_layers=False)
        for k, v in flags.items():
            setattr(cfg, k, v)
        return cfg

    model = modeling.BertForPreTraining(make_config()).to(dev)
    ids = torch.randint(0, V, (B, T), device=dev)
    tt = torch.zeros(B, T, dtype=torch.long, device=dev)
    am = torch.ones(B, T, dtype=torch.long, device=dev)

    model.eval()
    with torch.no_grad():
        enc, _ = model.bert(ids, tt, am)
        inner = model.bert.embeddings.manifold.inner(enc[-1], enc[-1])
    assert torch.isfinite(enc[-1]).all(), f"{name}: non-finite encoder output"
    assert (inner + 1).abs().max().item() < 1e-2, f"{name}: encoder output is off the hyperboloid"

    model.train()
    ps, srs = model(ids, tt, am)
    (ps.sum() + srs.sum()).backward()
    layer0 = [(n, p) for n, p in model.named_parameters() if n.startswith("bert.encoder.layer.0.")]
    grads = [p.grad for _, p in layer0 if p.grad is not None]
    no_grad = [n for n, p in layer0 if p.grad is None]
    assert grads, f"{name}: no gradient reaches layer 0"
    assert all(torch.isfinite(g).all() for g in grads), f"{name}: non-finite layer-0 grads"
    assert sum(g.norm() for g in grads) > 0, f"{name}: zero layer-0 grads"

    clf = modeling.BertForSequenceClassification(make_config(), num_labels=2)
    res = clf.load_state_dict(model.state_dict(), strict=False)
    bad = [k for k in res.missing_keys + res.unexpected_keys if k.startswith("bert.")]
    assert not bad, f"{name}: encoder keys do not transfer to the classifier: {bad[:5]}"

    n_params = sum(p.numel() for p in model.parameters())
    print(f"  {name:15s} ok  (tiny model: {n_params:,} params)"
          + (f"  [no grad: {', '.join(n.split('layer.0.')[1] for n in no_grad)}]" if no_grad else ""))

print("ALL OK")

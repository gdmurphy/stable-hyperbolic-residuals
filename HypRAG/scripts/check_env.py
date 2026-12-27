#!/usr/bin/env python3
"""Environment + model smoke test: imports, then a forward/backward pass of a tiny model with
each residual and each available attention backend. Ends with "ALL OK"."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import torch  # noqa: E402

from hyprag.models import ALBertConfig, ALBertForPreTraining  # noqa: E402

print(f"torch {torch.__version__}, CUDA available: {torch.cuda.is_available()}")
for module in ("transformers", "deepspeed", "datasets", "geoopt", "pydantic"):
    print(f"{module} {__import__(module).__version__}")

device = "cuda" if torch.cuda.is_available() else "cpu"
backends = ["sdpa"]
try:
    import flash_attn

    print(f"flash_attn {flash_attn.__version__}")
    if device == "cuda":
        backends.append("flash_attention_2")
except ImportError:
    print("flash_attn not installed: use attn_implementation=sdpa")

dtype = torch.bfloat16 if device == "cuda" else torch.float32
for residual in ("lresnet", "tangent_attn_res"):
    for backend in backends:
        config = ALBertConfig(
            vocab_size=128, hidden_size=64, num_hidden_layers=2, num_attention_heads=4,
            intermediate_size=256, max_position_embeddings=64, residual_type=residual,
            attn_implementation=backend,
        )
        model = ALBertForPreTraining(config).to(device, dtype)
        input_ids = torch.randint(1, 128, (2, 32), device=device)
        out = model(input_ids=input_ids, labels=input_ids)
        out.loss.backward()
        assert torch.isfinite(out.loss), (residual, backend)
        print(f"{residual:17s} {backend:18s} loss {out.loss.item():.3f}  ok")
print("ALL OK")

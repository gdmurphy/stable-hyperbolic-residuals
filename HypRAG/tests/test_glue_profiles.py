"""run_glue.py profile checks against the config.json fields of each published checkpoint."""
import pytest

from run_glue import MODEL_PROFILES, checkpoint_config_mismatches

BASE = {"num_hidden_layers": 12, "num_attention_heads": 12, "vocab_size": 30522, "max_position_embeddings": 2048}
# The distinguishing fields of the four published config.json files.
PUBLISHED = {
    "h756-lresnet": {"hidden_size": 756, "initializer_range": 0.02, "residual_type": "lresnet"},
    "h756-tangentattnres": {"hidden_size": 756, "initializer_range": 0.02, "residual_type": "tangent_attn_res"},
    "h1512-lresnet": {"hidden_size": 1512, "initializer_range": 0.01414213562373095, "residual_type": "lresnet"},
    "h1512-tangentattnres": {
        "hidden_size": 1512,
        "initializer_range": 0.01414213562373095,
        "residual_type": "tangent_attn_res",
    },
}


@pytest.mark.parametrize("name", sorted(PUBLISHED))
def test_each_published_config_matches_only_its_profile(name):
    config = {**BASE, **PUBLISHED[name]}
    for profile_name, profile in MODEL_PROFILES.items():
        assert (not checkpoint_config_mismatches(config, profile)) == (profile_name == name)


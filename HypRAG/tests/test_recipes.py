"""The four Stage 1 recipes: shared settings, the intended differences, and batch resolution."""
from pathlib import Path

import pytest

from hyprag.config import read_config, resolve_batching

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs" / "stage1"
MODELS = {
    "h756-lresnet": (756, "lresnet", None),
    "h756-tangentattnres": (756, "tangent_attn_res", None),
    "h1512-lresnet": (1512, "lresnet", 0.01414213562373095),
    "h1512-tangentattnres": (1512, "tangent_attn_res", 0.01414213562373095),
}


def load(name):
    return read_config(CONFIG_DIR / f"{name}.yaml")


@pytest.mark.parametrize("name", sorted(MODELS))
def test_intended_differences(name):
    hidden, residual, init = MODELS[name]
    config = load(name)
    assert config.model_args.hidden_size == hidden
    assert config.model_args.residual_type == residual
    assert config.model_args.initializer_range == init
    assert config.model_args.intermediate_size == (3072 if hidden == 756 else 6048)


def test_everything_else_is_shared():
    def shared(config):
        dump = config.model_dump()
        for key in ("output_dir", "wandb_run_name"):
            dump["train_args"].pop(key)
        for key in ("hidden_size", "residual_type", "initializer_range", "intermediate_size"):
            dump["model_args"].pop(key)
        return dump

    reference = shared(load("h756-lresnet"))
    for name in MODELS:
        assert shared(load(name)) == reference, name
    train = load("h756-lresnet").train_args
    assert (train.num_epochs, train.schedule_num_epochs, train.warmup_steps) == (40, 160, 500)
    assert load("h756-lresnet").data_args.batch_size * train.gradient_accumulation_steps == 480


@pytest.mark.parametrize(
    "world,micro,expected",
    [(32, 3, (96, 5)), (8, 4, (32, 15)), (8, 2, (16, 30)), (4, 1, (4, 120)), (1, 4, (4, 120))],
)
def test_resolve_batching_keeps_480_per_update(world, micro, expected):
    config = load("h1512-tangentattnres")
    assert resolve_batching(config, world, micro) == 480
    assert (config.data_args.batch_size, config.train_args.gradient_accumulation_steps) == expected


def test_resolve_batching_rejects_indivisible():
    with pytest.raises(ValueError):
        resolve_batching(load("h756-lresnet"), 7, 1)


def test_resolve_batching_defaults_to_config():
    config = load("h756-lresnet")
    assert resolve_batching(config, 32, None) == 480
    assert (config.data_args.batch_size, config.train_args.gradient_accumulation_steps) == (96, 5)


def test_overrides_are_validated_together_not_one_by_one():
    import importlib.util
    spec = importlib.util.spec_from_file_location("train_overrides", Path(__file__).resolve().parents[1] / "train.py")
    source = spec.loader.get_source("train_overrides")
    namespace = {}
    # apply_overrides only; train.py's module-level imports (DeepSpeed) are not needed here.
    exec(source[source.index("def apply_overrides"):source.index("def main")], namespace)
    config = namespace["apply_overrides"](
        load("h756-lresnet"), {"train_args.schedule_num_epochs": 2, "train_args.num_epochs": 1}
    )
    assert (config.train_args.num_epochs, config.train_args.schedule_num_epochs) == (1, 2)
    with pytest.raises(ValueError):
        namespace["apply_overrides"](load("h756-lresnet"), {"train_args.nonexistent": 1})

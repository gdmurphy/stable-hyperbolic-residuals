"""Schema of the Stage 1 YAML recipes (configs/stage1/*.yaml)."""
import math
from typing import Literal, Optional

import yaml
from pydantic import BaseModel, ConfigDict, field_validator, model_validator


class TrainArgs(BaseModel):
    model_config = ConfigDict(validate_assignment=True)

    num_epochs: int
    # LR-schedule horizon, independent of the epochs actually executed. Every published
    # Stage 1 model follows a 160-epoch cosine schedule and is evaluated after 40 epochs.
    schedule_num_epochs: Optional[int] = None
    learning_rate: float
    adam_beta1: float
    adam_beta2: float
    weight_decay: float
    eps: float = 1e-8
    max_grad_norm: float = 0.0
    warmup_steps: int
    gradient_accumulation_steps: int = 1
    dtype: Literal["bf16"] = "bf16"
    checkpoint: Optional[str] = None  # an <output_dir>/epoch_N directory to resume from
    output_dir: Optional[str] = None
    save_epoch_model_every: int = 10  # standalone HF export every N epochs
    save_total_limit: Optional[int] = 3  # DeepSpeed recovery states kept (one per epoch)
    log_every: int = 10
    wandb: bool = False
    wandb_project_name: str = "hrag"
    wandb_run_name: Optional[str] = None
    wandb_mode: Optional[str] = None

    @model_validator(mode="after")
    def validate_schedule_num_epochs(self):
        if self.schedule_num_epochs is not None and self.schedule_num_epochs < self.num_epochs:
            raise ValueError("schedule_num_epochs must be at least num_epochs")
        return self


class DataArgs(BaseModel):
    tokenized_dataset: str  # hub id, or a local directory of parquet files
    dataset_revision: Optional[str] = None
    workers: int = 4
    # Global micro-batch: sequences per forward pass summed over all ranks. Each optimizer
    # update sees batch_size * gradient_accumulation_steps sequences.
    batch_size: int
    seed: int
    mlm_prob: float
    val_mlm_prob: float
    val_pct: float


class ModelArgs(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    model_name: str
    tokenizer_name: str
    seq_len: int = 2048
    hidden_size: int
    num_hidden_layers: int = 12
    num_attention_heads: int = 12
    intermediate_size: int
    initializer_range: Optional[float] = None  # None keeps bert-base-uncased's 0.02
    rope_theta: float = 10000.0
    norm_layer: Literal["layer_norm"] = "layer_norm"
    pooling: Literal["cls"] = "cls"
    residual_type: Literal["lresnet", "tangent_attn_res"]
    curvature_init: float = 1.0
    trainable_curvature: Literal[False] = False
    tie_word_embeddings: bool = True
    gradient_checkpointing: bool = False
    attn_implementation: Literal["flash_attention_2", "sdpa"] = "flash_attention_2"

    @field_validator("initializer_range")
    @classmethod
    def validate_initializer_range(cls, value):
        if value is not None and (not math.isfinite(value) or value <= 0):
            raise ValueError("initializer_range must be finite and positive")
        return value


class Config(BaseModel):
    model_config = ConfigDict(protected_namespaces=())

    train_args: TrainArgs
    data_args: DataArgs
    model_args: ModelArgs


def read_config(path) -> Config:
    with open(path) as handle:
        return Config(**yaml.safe_load(handle))


def resolve_batching(config, world_size, micro_batch_size_per_gpu):
    """Hold sequences-per-update fixed while fitting the micro-batch to the hardware."""
    per_update = config.data_args.batch_size * config.train_args.gradient_accumulation_steps
    if micro_batch_size_per_gpu is None:
        return per_update
    per_forward = int(micro_batch_size_per_gpu) * world_size
    if per_update % per_forward != 0:
        raise ValueError(
            f"{per_update} sequences per update is not divisible by micro_batch_size_per_gpu "
            f"({micro_batch_size_per_gpu}) x world size ({world_size}) = {per_forward}"
        )
    config.data_args.batch_size = per_forward
    config.train_args.gradient_accumulation_steps = per_update // per_forward
    return per_update

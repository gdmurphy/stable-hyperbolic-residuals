from transformers import AutoTokenizer

from .configuration_albert import ALBertConfig
from .modeling_albert import (
    ALBertForPreTraining,
    ALBertForSequenceClassification,
    ALBertModel,
)


def load_tokenizer(model_args):
    tokenizer = AutoTokenizer.from_pretrained(model_args.tokenizer_name)
    if model_args.seq_len is not None:
        tokenizer.model_max_length = model_args.seq_len
    return tokenizer


def build_pretraining_model(model_args):
    """Build a freshly initialised ALBertForPreTraining from a Stage 1 ``model_args`` block.

    The BERT config named by ``model_name`` (bert-base-uncased) supplies the base fields;
    every non-null field of ``model_args`` that ALBertConfig knows then overrides it.
    """
    tokenizer = load_tokenizer(model_args)
    model_config = ALBertConfig.from_pretrained(model_args.model_name)
    if model_config.vocab_size != len(tokenizer):
        model_config.vocab_size = len(tokenizer)
    model_config.max_position_embeddings = model_args.seq_len
    for attr, value in model_args.model_dump().items():
        if hasattr(model_config, attr) and value is not None:
            setattr(model_config, attr, value)

    model = ALBertForPreTraining(model_config)
    return {"model": model, "tokenizer": tokenizer, "config": model_config}

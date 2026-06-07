"""MPLR configuration. Extends Huginn's RecurrentConfig with multi-particle settings."""

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class MPLRConfig:
    # Multi-particle settings
    num_particles: int = 4  # K
    cross_talk_heads: int = 8  # attention heads for CrossTalk
    cross_talk_layers: int = 1  # number of CrossTalk layers per iteration
    quality_net_hidden: int = 256  # hidden dim for QualityNet MLP

    # Diversity regularization
    lambda_div: float = 0.1  # weight for log-det diversity loss
    init_noise_std: float = 0.02  # std of per-particle initialization noise

    # Training
    mean_recurrence: int = 16  # Huginn default
    mean_backprop_depth: int = 4  # Huginn default

    # Model dimensions (150M scale)
    n_embd: int = 1024  # hidden dimension
    n_layer_prelude: int = 2
    n_layer_core: int = 4  # layers in ParticleUpdate (shared across particles)
    n_layer_coda: int = 2
    num_attention_heads: int = 16
    num_key_value_heads: int = 4
    intermediate_size: int = 2560  # 2.5x n_embd (GQA-style)
    block_size: int = 1024  # max sequence length
    vocab_size: int = 50254
    padded_vocab_size: Optional[int] = None

    # Block settings
    block_class_name: str = "TransformerPreNormBlock"
    norm_eps: float = 1e-5
    bias: bool = False
    use_rope: bool = True
    rope_base: int = 50000
    attn_impl: str = "sdpa"

    # Init
    emb_scale: float = 1.0
    logit_scale: float = 1.0

    # Training hyperparams
    learning_rate: float = 3e-4
    weight_decay: float = 0.1
    beta1: float = 0.9
    beta2: float = 0.95
    batch_size: int = 32
    max_steps: int = 10000
    warmup_steps: int = 500
    grad_clip: float = 1.0

    # Dataset
    train_data_path: str = "data/gsm8k_train.jsonl"
    val_data_path: str = "data/gsm8k_val.jsonl"

    # System
    device: str = "cuda"
    dtype: str = "bfloat16"
    compile: bool = True
    log_interval: int = 50
    eval_interval: int = 500
    save_interval: int = 1000

    @property
    def head_dim(self) -> int:
        return self.n_embd // self.num_attention_heads

    @property
    def n_head(self) -> int:
        return self.num_attention_heads

    @property
    def n_kv_heads(self) -> int:
        return self.num_key_value_heads

    @property
    def n_rep(self) -> int:
        return self.num_attention_heads // self.num_key_value_heads

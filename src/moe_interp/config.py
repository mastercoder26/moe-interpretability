"""Configuration for the MoE interpretability research suite."""

from __future__ import annotations

from dataclasses import dataclass

import transformers


@dataclass
class MoEConfig:
    """Configuration for a small decoder-only MoE transformer.

    routing_mode:
      - "aux_loss":   Switch-Transformer style auxiliary load-balancing loss.
      - "aux_free":   DeepSeek-V3 style auxiliary-loss-free dynamic bias updates.
      - "dense":      No router; a single wide SwiGLU FFN matched to the MoE's
                      *active* FLOPs (top_k + n_shared_experts expert slots).
    """

    vocab_size: int = 96
    d_model: int = 128
    n_heads: int = 4
    n_layers: int = 4
    n_experts: int = 8
    n_shared_experts: int = 1
    top_k: int = 2
    d_ff: int = 256
    max_seq_len: int = 48
    routing_mode: str = "aux_free"  # "aux_free" | "aux_loss" | "dense"
    aux_loss_coeff: float = 0.015
    bias_lr: float = 0.008
    capacity_factor: float = 1.5
    dropout: float = 0.0
    seed: int = 0

    def __post_init__(self) -> None:
        if self.routing_mode not in {"aux_free", "aux_loss", "dense"}:
            raise ValueError(f"unknown routing_mode: {self.routing_mode}")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.n_experts < self.top_k:
            raise ValueError("n_experts must be >= top_k")

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def dense_ffn_width(self) -> int:
        """FFN width for the dense baseline so active FLOPs match the MoE.

        MoE active FFN width per token = (top_k routed + n_shared) * d_ff.
        """
        return (self.top_k + self.n_shared_experts) * self.d_ff

    def to_hf_config(self) -> transformers.PretrainedConfig:
        """Export a transformers.PretrainedConfig carrying MoE metadata."""
        return transformers.PretrainedConfig(
            vocab_size=self.vocab_size,
            hidden_size=self.d_model,
            num_hidden_layers=self.n_layers,
            num_attention_heads=self.n_heads,
            num_key_value_heads=self.n_heads,
            intermediate_size=self.dense_ffn_width,
            max_position_embeddings=self.max_seq_len,
            rms_norm_eps=1e-6,
            tie_word_embeddings=True,
            # MoE-specific extras (stored as attributes by PretrainedConfig)
            num_experts=self.n_experts,
            num_experts_per_tok=self.top_k,
            n_shared_experts=self.n_shared_experts,
            moe_routing_mode=self.routing_mode,
            moe_aux_loss_coeff=self.aux_loss_coeff,
            moe_bias_lr=self.bias_lr,
            moe_capacity_factor=self.capacity_factor,
            moe_d_ff=self.d_ff,
        )

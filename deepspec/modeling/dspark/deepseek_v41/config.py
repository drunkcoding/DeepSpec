"""Configuration builder for DeepSeek-V4.1-Flash (1214) DSpark draft models in DeepSpec."""

from __future__ import annotations

import copy

from transformers import PretrainedConfig

from deepspec.modeling.dspark.common import validate_target_layer_ids


TRAIN_ATTN_IMPLEMENTATION = "flex_attention"


def _get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


class DeepSeekV41DSparkConfig(PretrainedConfig):
    """
    Configuration for `DeepSeekV41DSparkModel` supporting both:
      1) Native `DeepSeek-V4.1-Flash-1214` 3-stage MoE + MLA-SWA-128 DSpark sidecar
         (`ffn_type="moe"`, `num_routed_experts=128`, `num_experts_per_tok=3`, `block_size=5`,
          `target_layer_ids=[36, 37, 38]`, `mask_token_id=128799`, `markov_rank=256`).
      2) Compact Dense MLA-SWA-128 DSpark (`ffn_type="dense"`, matching `--draft-arch dense_mla`
         to eliminate draft expert-routing memory bandwidth at high batch concurrency).
    """

    model_type = "deepseek_v41_dspark"

    def __init__(
        self,
        vocab_size: int = 129280,
        hidden_size: int = 5120,
        num_hidden_layers: int = 3,
        num_target_layers: int = 40,
        target_layer_ids: list[int] | None = None,
        # Compressed MLA-SWA-128 latent parameters (DeepSeek-V4.1-Flash technical report)
        num_attention_heads: int = 64,
        kv_latent_dim: int = 512,
        qk_rope_head_dim: int = 64,
        q_lora_rank: int = 1280,
        o_lora_rank: int = 1024,
        o_num_groups: int = 8,
        sliding_window: int = 128,
        max_position_embeddings: int = 1048576,
        rope_theta: float = 10000000.0,
        rms_norm_eps: float = 1e-6,
        initializer_range: float = 0.02,
        # FFN mode: "moe" (native 128 experts top-3 + 1 shared) or "dense" (SwiGLU)
        ffn_type: str = "moe",
        intermediate_size: int = 13824,
        moe_intermediate_size: int = 2304,
        num_routed_experts: int = 128,
        num_experts_per_tok: int = 3,
        num_shared_experts: int = 1,
        routed_scaling_factor: float = 2.5,
        # DSpark block-diffusion & semi-autoregressive heads
        block_size: int = 5,
        mask_token_id: int = 128799,
        num_anchors: int = 512,
        markov_rank: int = 256,
        markov_head_type: str = "vanilla",
        enable_confidence_head: bool = True,
        confidence_head_with_markov: bool = True,
        tie_word_embeddings: bool = False,
        has_embed_tokens: bool = False,
        **kwargs,
    ) -> None:
        super().__init__(tie_word_embeddings=tie_word_embeddings, **kwargs)
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        self.num_target_layers = int(num_target_layers)
        self.target_layer_ids = list(target_layer_ids or [36, 37, 38])

        self.num_attention_heads = int(num_attention_heads)
        self.kv_latent_dim = int(kv_latent_dim)
        self.qk_rope_head_dim = int(qk_rope_head_dim)
        self.q_lora_rank = int(q_lora_rank)
        self.o_lora_rank = int(o_lora_rank)
        self.o_num_groups = int(o_num_groups)
        self.sliding_window = int(sliding_window)
        self.max_position_embeddings = int(max_position_embeddings)
        self.rope_theta = float(rope_theta)
        self.rms_norm_eps = float(rms_norm_eps)
        self.initializer_range = float(initializer_range)

        self.ffn_type = str(ffn_type).lower()
        self.intermediate_size = int(intermediate_size)
        self.moe_intermediate_size = int(moe_intermediate_size)
        self.num_routed_experts = int(num_routed_experts)
        self.num_experts_per_tok = int(num_experts_per_tok)
        self.num_shared_experts = int(num_shared_experts)
        self.routed_scaling_factor = float(routed_scaling_factor)

        self.block_size = int(block_size)
        self.mask_token_id = int(mask_token_id)
        self.num_anchors = int(num_anchors)
        self.markov_rank = int(markov_rank)
        self.markov_head_type = str(markov_head_type)
        self.enable_confidence_head = bool(enable_confidence_head)
        self.confidence_head_with_markov = bool(confidence_head_with_markov)
        self.has_embed_tokens = bool(has_embed_tokens)


def build_draft_config(target_config, model_args) -> DeepSeekV41DSparkConfig:
    text_cfg = getattr(target_config, "text_config", target_config) if target_config is not None else None
    num_target_layers = int(
        _get(model_args, "num_target_layers", getattr(text_cfg, "num_hidden_layers", 40))
    )
    raw_layer_ids = _get(model_args, "target_layer_ids", [36, 37, 38])
    target_layer_ids = validate_target_layer_ids(raw_layer_ids, num_target_layers)

    conf_alpha = float(_get(model_args, "confidence_head_alpha", 1.0))
    enable_conf = conf_alpha > 0.0
    markov_rank = int(_get(model_args, "markov_rank", 256))

    cfg = DeepSeekV41DSparkConfig(
        vocab_size=int(_get(model_args, "vocab_size", getattr(text_cfg, "vocab_size", 129280))),
        hidden_size=int(_get(model_args, "hidden_size", getattr(text_cfg, "hidden_size", 5120))),
        num_hidden_layers=int(_get(model_args, "num_draft_layers", 3)),
        num_target_layers=num_target_layers,
        target_layer_ids=target_layer_ids,
        num_attention_heads=int(_get(model_args, "num_attention_heads", 64)),
        kv_latent_dim=int(_get(model_args, "kv_latent_dim", 512)),
        qk_rope_head_dim=int(_get(model_args, "qk_rope_head_dim", 64)),
        q_lora_rank=int(_get(model_args, "q_lora_rank", 1280)),
        o_lora_rank=int(_get(model_args, "o_lora_rank", 1024)),
        o_num_groups=int(_get(model_args, "o_num_groups", 8)),
        sliding_window=int(_get(model_args, "sliding_window", 128)),
        max_position_embeddings=int(
            _get(model_args, "max_position_embeddings", getattr(text_cfg, "max_position_embeddings", 1048576))
        ),
        rope_theta=float(_get(model_args, "rope_theta", getattr(text_cfg, "rope_theta", 10000000.0))),
        rms_norm_eps=float(_get(model_args, "rms_norm_eps", getattr(text_cfg, "rms_norm_eps", 1e-6))),
        ffn_type=str(_get(model_args, "ffn_type", "moe")),
        intermediate_size=int(_get(model_args, "intermediate_size", 13824)),
        moe_intermediate_size=int(_get(model_args, "moe_intermediate_size", 2304)),
        num_routed_experts=int(_get(model_args, "num_routed_experts", 128)),
        num_experts_per_tok=int(_get(model_args, "num_experts_per_tok", 3)),
        num_shared_experts=int(_get(model_args, "num_shared_experts", 1)),
        routed_scaling_factor=float(_get(model_args, "routed_scaling_factor", 2.5)),
        block_size=int(_get(model_args, "block_size", 5)),
        mask_token_id=int(_get(model_args, "mask_token_id", 128799)),
        num_anchors=int(_get(model_args, "num_anchors", 512)),
        markov_rank=markov_rank,
        markov_head_type=str(_get(model_args, "markov_head_type", "vanilla")),
        enable_confidence_head=enable_conf,
        confidence_head_with_markov=bool(_get(model_args, "confidence_head_with_markov", markov_rank > 0)),
    )
    cfg.architectures = ["DeepSeekV41DSparkModel"]
    cfg._attn_implementation = str(_get(model_args, "attn_implementation", TRAIN_ATTN_IMPLEMENTATION))
    return copy.deepcopy(cfg)


__all__ = [
    "DeepSeekV41DSparkConfig",
    "TRAIN_ATTN_IMPLEMENTATION",
    "build_draft_config",
]

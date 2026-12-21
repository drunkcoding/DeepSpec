"""Configuration builder for Qwen3/Qwen4 DFlash2 draft models in DeepSpec."""

from __future__ import annotations

import copy

from transformers.models.qwen3.configuration_qwen3 import Qwen3Config

from deepspec.modeling.dspark.common import validate_target_layer_ids


TRAIN_ATTN_IMPLEMENTATION = "flex_attention"


def _get(obj, key: str, default=None):
    if isinstance(obj, dict):
        return obj.get(key, default)
    return getattr(obj, key, default)


def build_dflash2_draft_config(target_config, model_args) -> Qwen3Config:
    """
    Build a `Qwen3Config` matching `RadixArk/Qwen4-35B-A3B-Dflash2` (81-tensor contract)
    while allowing overrides for custom hidden/head dims (e.g. draft `head_dim=128` vs
    Qwen4 target `head_dim=256`), causal sliding-window attention (`2048`), dynamic convs,
    Top-16 selector, and optional DeepSpec confidence head.
    """
    text_cfg = getattr(target_config, "text_config", target_config)
    num_target_layers = int(getattr(text_cfg, "num_hidden_layers", 40))
    num_draft_layers = int(_get(model_args, "num_draft_layers", 5))
    target_layer_ids = validate_target_layer_ids(
        _get(model_args, "target_layer_ids"),
        num_target_layers,
    )

    hidden_size = int(_get(model_args, "hidden_size", getattr(text_cfg, "hidden_size", 2048)))
    intermediate_size = int(
        _get(model_args, "intermediate_size", getattr(text_cfg, "intermediate_size", 6144))
    )
    num_attention_heads = int(
        _get(model_args, "num_attention_heads", getattr(text_cfg, "num_attention_heads", 16))
    )
    num_key_value_heads = int(
        _get(model_args, "num_key_value_heads", getattr(text_cfg, "num_key_value_heads", 2))
    )
    # CRITICAL: RadixArk/Qwen4-35B-A3B-Dflash2 uses head_dim=128 while Qwen4 target uses 256
    head_dim = int(_get(model_args, "head_dim", 128))
    vocab_size = int(_get(model_args, "vocab_size", getattr(text_cfg, "vocab_size", 248320)))

    sliding_window = _get(model_args, "sliding_window", 2048)
    use_sliding_window = sliding_window is not None and int(sliding_window) > 0
    layer_type = "sliding_attention" if use_sliding_window else "full_attention"
    is_causal = bool(_get(model_args, "is_causal", True))

    confidence_head_alpha = float(_get(model_args, "confidence_head_alpha", 0.0))
    enable_confidence_head = confidence_head_alpha > 0.0

    draft_config = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=hidden_size,
        intermediate_size=intermediate_size,
        num_hidden_layers=num_draft_layers,
        num_attention_heads=num_attention_heads,
        num_key_value_heads=num_key_value_heads,
        head_dim=head_dim,
        hidden_act=str(_get(model_args, "hidden_act", getattr(text_cfg, "hidden_act", "silu"))),
        max_position_embeddings=int(
            _get(model_args, "max_position_embeddings", getattr(text_cfg, "max_position_embeddings", 1048576))
        ),
        initializer_range=float(getattr(text_cfg, "initializer_range", 0.02)),
        rms_norm_eps=float(_get(model_args, "rms_norm_eps", getattr(text_cfg, "rms_norm_eps", 1e-6))),
        use_cache=True,
        tie_word_embeddings=False,
        rope_theta=float(_get(model_args, "rope_theta", getattr(text_cfg, "rope_theta", 10000000.0))),
        attention_bias=False,
        attention_dropout=0.0,
        use_sliding_window=use_sliding_window,
        sliding_window=int(sliding_window) if use_sliding_window else None,
        max_window_layers=num_draft_layers if use_sliding_window else 0,
        layer_types=[layer_type] * num_draft_layers,
    )

    # Serving checkpoints use "DFlash2DraftModel" for SGLang / vLLM / dflash compatibility
    draft_config.architectures = [str(_get(model_args, "architecture_name", "DFlash2DraftModel"))]
    draft_config._attn_implementation = str(_get(model_args, "attn_implementation", TRAIN_ATTN_IMPLEMENTATION))
    draft_config.num_target_layers = num_target_layers
    draft_config.target_layer_ids = list(target_layer_ids)
    draft_config.draft_vocab_size = vocab_size
    draft_config.has_embed_tokens = False
    draft_config.is_causal = is_causal
    draft_config.block_size = int(_get(model_args, "block_size", 8))
    draft_config.mask_token_id = int(_get(model_args, "mask_token_id", 248077))
    draft_config.num_anchors = int(_get(model_args, "num_anchors", 512))
    draft_config.conv_kernel_size = int(_get(model_args, "conv_kernel_size", 2))
    draft_config.conv_group_size = int(_get(model_args, "conv_group_size", 16))
    draft_config.selector_rank = int(_get(model_args, "selector_rank", 256))
    draft_config.selector_top_k = int(_get(model_args, "selector_top_k", 16))
    draft_config.selector_type = str(_get(model_args, "selector_type", "standard"))
    draft_config.enable_confidence_head = enable_confidence_head
    draft_config.confidence_stop_gradient = bool(_get(model_args, "confidence_stop_gradient", True))
    return copy.deepcopy(draft_config)


__all__ = [
    "TRAIN_ATTN_IMPLEMENTATION",
    "build_dflash2_draft_config",
]

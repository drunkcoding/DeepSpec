"""Native Qwen3/Qwen4 DFlash2 model for DeepSpec (packed FlexAttention training + SGLang/vLLM export)."""

from __future__ import annotations

from typing import Callable, Optional

import torch
from torch import nn
from torch.nn.attention.flex_attention import create_block_mask
from transformers.cache_utils import Cache
from transformers.models.qwen3.modeling_qwen3 import (
    ALL_ATTENTION_FUNCTIONS,
    FlashAttentionKwargs,
    GradientCheckpointingLayer,
    Qwen3MLP,
    Qwen3PreTrainedModel,
    Qwen3RMSNorm,
    Qwen3RotaryEmbedding,
    eager_attention_forward,
    rotate_half,
)
from typing_extensions import Tuple, Unpack

from deepspec.modeling.dspark.common import (
    AcceptRatePredictor,
    build_eval_mask,
    create_noise_embed,
    create_position_ids,
    log_sampler_stats,
    sample_anchor_positions,
)
from .conv import GroupedDynamicCausalConv
from .loss import DFlash2ForwardOutput
from .selector import build_candidate_selector


def apply_rotary_pos_emb(q: torch.Tensor, k: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor, unsqueeze_dim: int = 1):
    cos = cos.unsqueeze(unsqueeze_dim)
    sin = sin.unsqueeze(unsqueeze_dim)
    q_len = q.size(-2)
    q_embed = (q * cos[..., -q_len:, :]) + (rotate_half(q) * sin[..., -q_len:, :])
    k_embed = (k * cos) + (rotate_half(k) * sin)
    return q_embed, k_embed


def _sdpa_causal_swa_mask(
    query: torch.Tensor,
    key: torch.Tensor,
    *,
    is_causal: bool,
    sliding_window: int | None,
) -> torch.Tensor:
    q_len = query.shape[-2]
    k_len = key.shape[-2]
    q_pos = k_len - q_len + torch.arange(q_len, device=query.device)[:, None]
    k_pos = torch.arange(k_len, device=query.device)[None, :]
    visible = torch.ones((q_len, k_len), dtype=torch.bool, device=query.device)
    if is_causal:
        visible &= k_pos <= q_pos
    if sliding_window is not None:
        visible &= (q_pos - k_pos) < int(sliding_window)
        if not is_causal:
            visible &= (k_pos - q_pos) < int(sliding_window)
    return visible[None, None]


def create_dflash2_attention_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    is_causal: bool,
    sliding_window: int | None,
    device: torch.device,
):
    """
    Build packed multi-anchor FlexAttention BlockMask matching DFlash2 inference semantics:
    - Target context (`kv_idx < seq_len`): visible when `kv_idx < anchor_pos` (slot 0 is `anchor_pos` itself)
      and within `sliding_window` (`(anchor_pos + q_offset - kv_idx) < sliding_window`).
    - Intra-block (`kv_idx >= seq_len`): visible within same `block_id`, plus `kv_offset <= q_offset`
      when `is_causal=True` (matching `RadixArk/Qwen4-35B-A3B-Dflash2`).
    """
    win = int(sliding_window) if (sliding_window is not None and int(sliding_window) > 0) else 0

    def dflash2_mask_mod(b, h, q_idx, kv_idx):
        del h
        q_block_id = q_idx // block_size
        q_offset = q_idx - q_block_id * block_size
        anchor_pos = anchor_positions[b, q_block_id]
        abs_q_pos = anchor_pos + q_offset

        is_context = kv_idx < seq_len
        mask_context = is_context & (kv_idx < anchor_pos)
        if win > 0:
            mask_context = mask_context & ((abs_q_pos - kv_idx) < win)

        is_draft = kv_idx >= seq_len
        kv_rel = kv_idx - seq_len
        kv_block_id = kv_rel // block_size
        kv_offset = kv_rel - kv_block_id * block_size
        mask_draft = is_draft & (q_block_id == kv_block_id)
        if is_causal:
            mask_draft = mask_draft & (kv_offset <= q_offset)

        is_valid = block_keep_mask[b, q_block_id]
        return (mask_context | mask_draft) & is_valid

    bsz, num_blocks = anchor_positions.shape
    return create_block_mask(
        dflash2_mask_mod,
        B=bsz,
        H=None,
        Q_LEN=num_blocks * block_size,
        KV_LEN=seq_len + num_blocks * block_size,
        device=device,
    )


class Qwen3DFlash2Attention(nn.Module):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.head_dim = int(getattr(config, "head_dim", config.hidden_size // config.num_attention_heads))
        self.num_attention_heads = int(config.num_attention_heads)
        self.num_key_value_heads = int(config.num_key_value_heads)
        self.num_key_value_groups = self.num_attention_heads // self.num_key_value_heads
        self.scaling = self.head_dim**-0.5
        self.attention_dropout = float(getattr(config, "attention_dropout", 0.0))

        layer_types = getattr(config, "layer_types", None)
        layer_type = layer_types[layer_idx] if layer_types else "sliding_attention"
        cfg_is_causal = getattr(config, "is_causal", None)
        self.default_is_causal = (layer_type == "sliding_attention") if cfg_is_causal is None else bool(cfg_is_causal)
        self.is_causal = False
        self.sliding_window = (
            int(config.sliding_window)
            if (layer_type == "sliding_attention" and getattr(config, "sliding_window", None))
            else None
        )

        bias = bool(getattr(config, "attention_bias", False))
        self.q_proj = nn.Linear(config.hidden_size, self.num_attention_heads * self.head_dim, bias=bias)
        self.k_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.v_proj = nn.Linear(config.hidden_size, self.num_key_value_heads * self.head_dim, bias=bias)
        self.o_proj = nn.Linear(self.num_attention_heads * self.head_dim, config.hidden_size, bias=bias)
        self.q_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)
        self.k_norm = Qwen3RMSNorm(self.head_dim, eps=config.rms_norm_eps)

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor],
        past_key_values: Optional[Cache] = None,
        cache_position: Optional[torch.LongTensor] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        bsz, q_len = hidden_states.shape[:-1]
        ctx_len = target_hidden_states.shape[1]

        q = self.q_proj(hidden_states).view(bsz, q_len, self.num_attention_heads, self.head_dim)
        q = self.q_norm(q).transpose(1, 2)

        k_ctx = self.k_proj(target_hidden_states)
        k_noise = self.k_proj(hidden_states)
        v_ctx = self.v_proj(target_hidden_states)
        v_noise = self.v_proj(hidden_states)

        k = torch.cat([k_ctx, k_noise], dim=1).view(bsz, ctx_len + q_len, self.num_key_value_heads, self.head_dim)
        v = torch.cat([v_ctx, v_noise], dim=1).view(bsz, ctx_len + q_len, self.num_key_value_heads, self.head_dim)
        k = self.k_norm(k).transpose(1, 2)
        v = v.transpose(1, 2)

        cos, sin = position_embeddings
        q, k = apply_rotary_pos_emb(q, k, cos, sin)

        if past_key_values is not None:
            cache_kwargs = {"sin": sin, "cos": cos, "cache_position": cache_position}
            k, v = past_key_values.update(k, v, self.layer_idx, cache_kwargs)

        attn_impl = str(getattr(self.config, "_attn_implementation", "sdpa"))
        if attn_impl == "flex_attention" and self.num_key_value_groups > 1:
            kv_seq_len = k.shape[-2]
            k = k.repeat_interleave(self.num_key_value_groups, dim=1).reshape(
                bsz, self.num_attention_heads, kv_seq_len, self.head_dim
            )
            v = v.repeat_interleave(self.num_key_value_groups, dim=1).reshape(
                bsz, self.num_attention_heads, kv_seq_len, self.head_dim
            )

        if attention_mask is None and attn_impl != "flex_attention":
            if self.default_is_causal or self.sliding_window is not None:
                attention_mask = _sdpa_causal_swa_mask(
                    q,
                    k,
                    is_causal=self.default_is_causal,
                    sliding_window=self.sliding_window,
                )

        attn_fn: Callable = eager_attention_forward if attn_impl == "eager" else ALL_ATTENTION_FUNCTIONS[attn_impl]
        self.is_causal = False
        kwargs["is_causal"] = False
        attn_output, attn_weights = attn_fn(
            self,
            q,
            k,
            v,
            attention_mask,
            dropout=0.0 if not self.training else self.attention_dropout,
            scaling=self.scaling,
            sliding_window=self.sliding_window if attn_impl != "flex_attention" else None,
            **kwargs,
        )
        attn_output = attn_output.reshape(bsz, q_len, self.num_attention_heads * self.head_dim)
        return self.o_proj(attn_output), attn_weights


class Qwen3DFlash2DecoderLayer(GradientCheckpointingLayer):
    def __init__(self, config, layer_idx: int) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.self_attn = Qwen3DFlash2Attention(config=config, layer_idx=layer_idx)
        self.mlp = Qwen3MLP(config)
        self.input_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        conv_k = int(getattr(config, "conv_kernel_size", 2))
        conv_g = int(getattr(config, "conv_group_size", 16))
        self.attention_conv = GroupedDynamicCausalConv(self.hidden_size, conv_k, conv_g)
        self.mlp_conv = GroupedDynamicCausalConv(self.hidden_size, conv_k, conv_g)

    def forward(
        self,
        target_hidden_states: Optional[torch.Tensor] = None,
        hidden_states: Optional[torch.Tensor] = None,
        attention_mask: Optional[torch.Tensor] = None,
        position_ids: Optional[torch.LongTensor] = None,
        past_key_value: Optional[Cache] = None,
        output_attentions: Optional[bool] = False,
        use_cache: Optional[bool] = False,
        cache_position: Optional[torch.LongTensor] = None,
        position_embeddings: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        conv_block_size: Optional[int] = None,
        **kwargs: Unpack[FlashAttentionKwargs],
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        hidden_states, attn_dyn_out = self.attention_conv.prepare(
            hidden_states, block_size=conv_block_size
        )
        hidden_states = self.self_attn(
            hidden_states=hidden_states,
            target_hidden_states=target_hidden_states,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=past_key_value,
            output_attentions=output_attentions,
            use_cache=use_cache,
            cache_position=cache_position,
            position_embeddings=position_embeddings,
            **kwargs,
        )[0]
        hidden_states = self.attention_conv.finish(
            hidden_states, attn_dyn_out, block_size=conv_block_size
        )
        hidden_states = residual + hidden_states

        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, mlp_dyn_out = self.mlp_conv.prepare(
            hidden_states, block_size=conv_block_size
        )
        hidden_states = self.mlp(hidden_states)
        hidden_states = self.mlp_conv.finish(
            hidden_states, mlp_dyn_out, block_size=conv_block_size
        )
        return residual + hidden_states


class Qwen3DFlash2Model(Qwen3PreTrainedModel):
    """
    Full DFlash2 draft model integrated natively with DeepSpec's FSDP `BaseTrainer` and `BaseEvaluator`.

    - During training: holds frozen copies of target `embed_tokens` and `lm_head` (populated via
      `initialize_embeddings_and_head`), samples `num_anchors` random blocks of size `block_size` (8 =
      1 anchor + 7 mask slots), runs packed causal SWA-2048 FlexAttention + block-isolated 2-tap
      `GroupedDynamicCausalConv`, discards slot 0 (`[:, :, 1:, :]`), and computes unary logits +
      Top-16 `CandidateSelector` scores.
    - On serving export (`export_serving_state_dict`): strips `embed_tokens` & `lm_head` and normalizes
      `candidate_selector.*_codebook` keys to emit the exact 81-tensor / 395,158,784-param RadixArk format.
    """

    _no_split_modules = ["Qwen3DFlash2DecoderLayer"]

    @classmethod
    def from_pretrained(cls, *args, **kwargs):
        kwargs.setdefault(
            "key_mapping",
            {
                f"candidate_selector.{name}": f"candidate_selector.{name}.weight"
                for name in ("predecessor_codebook", "successor_codebook")
            },
        )
        return super().from_pretrained(*args, **kwargs)

    def __init__(self, config) -> None:
        super().__init__(config)
        self.config = config
        self.target_layer_ids = [int(x) for x in config.target_layer_ids]
        self.block_size = int(getattr(config, "block_size", 8))
        if self.block_size < 2:
            raise ValueError(f"DFlash2 requires block_size >= 2 (1 anchor + >=1 proposal), got {self.block_size}")
        self.proposal_len = self.block_size - 1
        self.mask_token_id = int(config.mask_token_id)
        self.num_anchors = int(getattr(config, "num_anchors", 512))
        self.is_causal_draft = bool(getattr(config, "is_causal", True))
        self.sliding_window = getattr(config, "sliding_window", 2048)

        # Frozen target input embeddings & LM head (populated from target model; omitted from 81-tensor export)
        target_embed_dim = int(getattr(config, "target_hidden_size", config.hidden_size))
        self.embed_tokens = nn.Embedding(
            config.vocab_size,
            target_embed_dim,
            padding_idx=getattr(config, "pad_token_id", None),
        )
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.set_embedding_head_trainable(False)

        self.layers = nn.ModuleList(
            [Qwen3DFlash2DecoderLayer(config, idx) for idx in range(config.num_hidden_layers)]
        )
        self.norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = Qwen3RotaryEmbedding(config)
        self.fc = nn.Linear(
            len(self.target_layer_ids) * target_embed_dim,
            config.hidden_size,
            bias=False,
        )
        self.hidden_norm = Qwen3RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.candidate_selector = build_candidate_selector(config)

        self.enable_confidence_head = bool(getattr(config, "enable_confidence_head", False))
        self.confidence_stop_gradient = bool(getattr(config, "confidence_stop_gradient", True))
        self.confidence_head: Optional[AcceptRatePredictor] = None
        if self.enable_confidence_head:
            self.confidence_head = AcceptRatePredictor(
                input_dim=int(config.hidden_size) + int(self.candidate_selector.rank)
            )

        self.post_init()
        # Re-apply exact no-op zero-inits after HF `post_init()` normal initialization!
        for layer in self.layers:
            layer.attention_conv.reset_parameters()
            layer.mlp_conv.reset_parameters()
        self.candidate_selector.reset_parameters()
        self.candidate_selector.reset_hybrid_parameters()

    def initialize_embeddings_and_head(
        self,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor,
        freeze: bool = True,
    ) -> None:
        emb_w = embed_tokens.weight if isinstance(embed_tokens, nn.Module) else embed_tokens
        head_w = lm_head.weight if isinstance(lm_head, nn.Module) else lm_head
        assert self.embed_tokens.weight.shape == emb_w.shape, (
            f"embed_tokens shape mismatch: {self.embed_tokens.weight.shape} vs {emb_w.shape}"
        )
        assert self.lm_head.weight.shape == head_w.shape, (
            f"lm_head shape mismatch: {self.lm_head.weight.shape} vs {head_w.shape}"
        )
        with torch.no_grad():
            self.embed_tokens.weight.copy_(emb_w.detach().to(self.embed_tokens.weight.dtype))
            self.lm_head.weight.copy_(head_w.detach().to(self.lm_head.weight.dtype))
        if freeze:
            self.set_embedding_head_trainable(False)

    def set_embedding_head_trainable(self, trainable: bool) -> None:
        self.embed_tokens.requires_grad_(trainable)
        self.lm_head.requires_grad_(trainable)

    def compute_logits(
        self,
        hidden_states: torch.Tensor,
        output_head: Optional[nn.Module] = None,
    ) -> torch.Tensor:
        head = self.lm_head if output_head is None else output_head
        return head(hidden_states)

    def forward_backbone(
        self,
        *,
        position_ids: torch.LongTensor,
        noise_embedding: torch.Tensor,
        target_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        conv_block_size: Optional[int] = None,
        **kwargs,
    ) -> torch.Tensor:
        hidden_states = noise_embedding
        fused_target = self.hidden_norm(self.fc(target_hidden_states))
        position_embeddings = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden_states=fused_target,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_value=past_key_values,
                use_cache=use_cache,
                position_embeddings=position_embeddings,
                conv_block_size=conv_block_size,
                **kwargs,
            )
        return self.norm(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
        *,
        selector_stop_gradient: bool = False,
    ) -> DFlash2ForwardOutput:
        bsz, seq_len = input_ids.shape
        device = input_ids.device

        anchor_positions, block_keep_mask = sample_anchor_positions(
            seq_len=seq_len,
            loss_mask=loss_mask,
            num_anchors=self.num_anchors,
            device=device,
        )
        noise_embedding = create_noise_embed(
            self.embed_tokens,
            input_ids,
            anchor_positions,
            block_keep_mask,
            mask_token_id=self.mask_token_id,
            block_size=self.block_size,
        )
        context_pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        draft_pos = create_position_ids(anchor_positions, self.block_size)
        full_position_ids = torch.cat([context_pos, draft_pos], dim=1)

        attn_impl = str(getattr(self.config, "_attn_implementation", "flex_attention"))
        if attn_impl == "flex_attention":
            attn_mask = create_dflash2_attention_mask(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                seq_len=seq_len,
                block_size=self.block_size,
                is_causal=self.is_causal_draft,
                sliding_window=self.sliding_window,
                device=device,
            )
        else:
            # CPU / unit-test eager or SDPA explicit 4D bool mask
            num_b = anchor_positions.size(1)
            q_len = num_b * self.block_size
            kv_len = seq_len + q_len
            q_idx = torch.arange(q_len, device=device).view(1, 1, q_len, 1)
            kv_idx = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
            q_blk = q_idx // self.block_size
            q_off = q_idx % self.block_size
            anc = anchor_positions.gather(1, q_blk.view(1, -1).expand(bsz, -1)).view(bsz, 1, q_len, 1)
            keep = block_keep_mask.gather(1, q_blk.view(1, -1).expand(bsz, -1)).view(bsz, 1, q_len, 1)
            m_ctx = (kv_idx < seq_len) & (kv_idx < anc)
            if self.sliding_window:
                m_ctx = m_ctx & ((anc + q_off - kv_idx) < int(self.sliding_window))
            kv_rel = (kv_idx - seq_len).clamp_min(0)
            m_dft = (kv_idx >= seq_len) & (q_blk == (kv_rel // self.block_size))
            if self.is_causal_draft:
                m_dft = m_dft & ((kv_rel % self.block_size) <= q_off)
            vis = (m_ctx | m_dft) & keep
            # Guard empty dummy blocks from all-False NaN rows in softmax
            vis = torch.where(keep, vis, kv_idx == 0)
            attn_mask = torch.zeros((bsz, 1, q_len, kv_len), device=device, dtype=noise_embedding.dtype)
            attn_mask.masked_fill_(~vis, torch.finfo(noise_embedding.dtype).min)

        output_hidden = self.forward_backbone(
            position_ids=full_position_ids,
            noise_embedding=noise_embedding,
            target_hidden_states=target_hidden_states,
            attention_mask=attn_mask,
            conv_block_size=self.block_size,
        )

        num_blocks = anchor_positions.size(1)
        output_hidden_4d = output_hidden.reshape(bsz, num_blocks, self.block_size, -1)
        # Discard slot 0 (clean anchor) and supervise slots 1..block_size-1 (`proposal_len = 7`)
        proposal_hidden = output_hidden_4d[:, :, 1:, :]

        label_offsets = torch.arange(1, self.block_size, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        safe_label_indices = torch.where(
            block_keep_mask.unsqueeze(-1),
            label_indices.clamp(max=seq_len - 1),
            torch.zeros_like(label_indices),
        )
        target_ids = torch.gather(
            input_ids.unsqueeze(1).expand(-1, num_blocks, -1),
            2,
            safe_label_indices,
        )

        aligned_target_logits = None
        if target_last_hidden_states is not None:
            target_pred_indices = (safe_label_indices - 1).clamp(min=0)
            aligned_target_hidden = torch.gather(
                target_last_hidden_states.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                2,
                target_pred_indices.unsqueeze(-1).expand(
                    -1, -1, -1, target_last_hidden_states.size(-1)
                ),
            )
            aligned_target_logits = self.compute_logits(aligned_target_hidden)

        eval_mask = build_eval_mask(
            seq_len=seq_len,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_label_indices,
            block_keep_mask=block_keep_mask,
        )
        log_sampler_stats(
            seq_len=seq_len,
            loss_mask=loss_mask,
            block_keep_mask=block_keep_mask,
            eval_mask=eval_mask,
            block_size=self.proposal_len,
            num_anchors=self.num_anchors,
        )

        anchor_token_ids = torch.gather(input_ids, 1, anchor_positions)
        prev_token_ids = torch.cat([anchor_token_ids.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1)

        unary_logits = self.compute_logits(proposal_hidden)
        selector_scores, candidate_ids, selector_ctx = self.candidate_selector.forward_train(
            unary_logits=unary_logits,
            hidden_states=proposal_hidden,
            prev_token_ids=prev_token_ids,
            stop_gradient=selector_stop_gradient,
        )

        confidence_pred = None
        if self.confidence_head is not None:
            conf_h = proposal_hidden.detach() if self.confidence_stop_gradient else proposal_hidden
            conf_ctx = selector_ctx.detach() if self.confidence_stop_gradient else selector_ctx
            confidence_pred = self.confidence_head(
                torch.cat([conf_h, conf_ctx.to(conf_h.dtype)], dim=-1)
            ).float()

        return DFlash2ForwardOutput(
            unary_logits=unary_logits,
            selector_scores=selector_scores,
            candidate_ids=candidate_ids,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            aligned_target_logits=aligned_target_logits,
            confidence_pred=confidence_pred,
        )

    @torch.no_grad()
    def propose_block(
        self,
        *,
        draft_input_ids: torch.Tensor,
        position_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        past_key_values_draft: Optional[Cache],
        start: int,
        temperature: float = 0.0,
        embed_tokens: Optional[nn.Module] = None,
        output_head: Optional[nn.Module] = None,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[torch.Tensor]]:
        """Single-block inference proposal used by `Qwen3DFlash2Evaluator`."""
        emb_layer = self.embed_tokens if embed_tokens is None else embed_tokens
        noise_emb = emb_layer(draft_input_ids)
        cache_len = 0 if past_key_values_draft is None else past_key_values_draft.get_seq_length()
        draft_pos = position_ids[:, cache_len : start + draft_input_ids.size(1)]

        block_hidden = self.forward_backbone(
            position_ids=draft_pos,
            noise_embedding=noise_emb,
            target_hidden_states=target_hidden_states,
            past_key_values=past_key_values_draft,
            use_cache=past_key_values_draft is not None,
            conv_block_size=None,
        )
        if past_key_values_draft is not None:
            past_key_values_draft.crop(start)

        prop_hidden = block_hidden[:, 1:, :]  # [B, block_size - 1, H]
        unary_logits = self.compute_logits(prop_hidden, output_head=output_head)
        selected_tokens, draft_probs, selector_ctx = self.candidate_selector.select_block(
            unary_logits=unary_logits,
            hidden_states=prop_hidden,
            anchor_ids=draft_input_ids[:, 0],
            temperature=temperature,
        )

        conf_logits = None
        if self.confidence_head is not None:
            conf_logits = self.confidence_head(
                torch.cat([prop_hidden, selector_ctx.to(prop_hidden.dtype)], dim=-1)
            ).float()

        return selected_tokens, draft_probs, conf_logits


# Alias matching official HuggingFace config.json `architectures: ["DFlash2DraftModel"]`
DFlash2DraftModel = Qwen3DFlash2Model

__all__ = [
    "DFlash2DraftModel",
    "Qwen3DFlash2Attention",
    "Qwen3DFlash2DecoderLayer",
    "Qwen3DFlash2Model",
    "create_dflash2_attention_mask",
]

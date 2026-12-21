"""Native DeepSeek-V4.1-Flash (1214) DSpark Draft Model (MLA-SWA-128 + 128-Expert Top-3 MoE / Dense MLA)."""

from __future__ import annotations

from typing import Optional

import torch
from torch import nn
from torch.nn import functional as F
from torch.nn.attention.flex_attention import create_block_mask, flex_attention
from transformers import PreTrainedModel
from transformers.cache_utils import Cache

from deepspec.modeling.dspark.common import (
    AcceptRatePredictor,
    DSparkForwardOutput,
    build_eval_mask,
    create_noise_embed,
    create_position_ids,
    log_sampler_stats,
    sample_anchor_positions,
)
from deepspec.modeling.dspark.markov_head import build_markov_head
from deepspec.utils.sampling import sample_tokens
from .config import DeepSeekV41DSparkConfig


class DeepSeekRMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = float(eps)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_dtype = x.dtype
        xf = x.float()
        var = xf.pow(2).mean(dim=-1, keepdim=True)
        return (xf * torch.rsqrt(var + self.eps)).to(orig_dtype) * self.weight


class DecoupledRotaryEmbedding(nn.Module):
    """RoPE applied strictly to the `qk_rope_head_dim` (64-dim) slice of MLA queries and keys."""

    def __init__(self, rope_dim: int = 64, theta: float = 10000000.0) -> None:
        super().__init__()
        self.rope_dim = int(rope_dim)
        inv_freq = 1.0 / (float(theta) ** (torch.arange(0, self.rope_dim, 2, dtype=torch.float32) / self.rope_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)

    def forward(self, x: torch.Tensor, position_ids: torch.LongTensor) -> tuple[torch.Tensor, torch.Tensor]:
        freqs = torch.einsum("bs,d->bsd", position_ids.float(), self.inv_freq.to(x.device))
        emb = torch.cat([freqs, freqs], dim=-1)
        return emb.cos().to(x.dtype), emb.sin().to(x.dtype)


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    h = x.shape[-1] // 2
    return torch.cat((-x[..., h:], x[..., :h]), dim=-1)


def apply_decoupled_rope(
    q_rope: torch.Tensor,
    k_rope: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    # q_rope: [B, H, Q_LEN, D_r], k_rope: [B, 1, KV_LEN, D_r], cos/sin: [B, KV_LEN, D_r]
    cos_u = cos.unsqueeze(1)
    sin_u = sin.unsqueeze(1)
    q_len = q_rope.size(-2)
    q_out = (q_rope * cos_u[..., -q_len:, :]) + (_rotate_half(q_rope) * sin_u[..., -q_len:, :])
    k_out = (k_rope * cos_u) + (_rotate_half(k_rope) * sin_u)
    return q_out, k_out


def create_dsv41_dspark_block_mask(
    *,
    anchor_positions: torch.Tensor,
    block_keep_mask: torch.Tensor,
    seq_len: int,
    block_size: int,
    sliding_window: int,
    device: torch.device,
):
    """
    DeepSeek-V4.1-Flash DSpark packed FlexAttention mask:
    - Draft block is **bidirectional** across its `block_size` (5) positions (`q_block_id == kv_block_id`).
    - Target context visibility (`kv_idx < anchor_pos`) is bounded by `SWA-128` (`anchor_pos - kv_idx <= sliding_window`).
    """
    win = int(sliding_window)

    def mask_mod(b, h, q_idx, kv_idx):
        del h
        q_block_id = q_idx // block_size
        anchor_pos = anchor_positions[b, q_block_id]

        is_ctx = kv_idx < seq_len
        mask_ctx = is_ctx & (kv_idx < anchor_pos)
        if win > 0:
            mask_ctx = mask_ctx & ((anchor_pos - kv_idx) <= win)

        is_dft = kv_idx >= seq_len
        kv_block_id = (kv_idx - seq_len) // block_size
        mask_dft = is_dft & (q_block_id == kv_block_id)

        return (mask_ctx | mask_dft) & block_keep_mask[b, q_block_id]

    bsz, num_blocks = anchor_positions.shape
    return create_block_mask(
        mask_mod,
        B=bsz,
        H=None,
        Q_LEN=num_blocks * block_size,
        KV_LEN=seq_len + num_blocks * block_size,
        device=device,
    )


class DeepSeekV41MLASWAAttention(nn.Module):
    """
    DeepSeek-V4.1-Flash Shared-Latent MLA + SWA-128 Attention:
      - One 512-wide `kv_latent` per token serves as BOTH NoPE key and value across all 64 query heads
        (no separate V projection), paired with a 64-dim decoupled RoPE key (`512 + 64 = 576` total K dim).
      - Low-rank Q projection (`hidden -> q_lora_rank=1280 -> 64 * (512 + 64)`).
      - Grouped low-rank O projection (`8` groups, `o_lora_rank=1024 -> hidden=5120`).
    """

    def __init__(self, config: DeepSeekV41DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.config = config
        self.layer_idx = layer_idx
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.kv_latent_dim = int(config.kv_latent_dim)
        self.rope_dim = int(config.qk_rope_head_dim)
        self.qk_head_dim = self.kv_latent_dim + self.rope_dim
        self.q_lora_rank = int(config.q_lora_rank)
        self.o_lora_rank = int(config.o_lora_rank)
        self.o_num_groups = int(config.o_num_groups)
        self.sliding_window = int(config.sliding_window)
        self.scaling = self.qk_head_dim**-0.5

        if self.num_heads % self.o_num_groups != 0 or self.o_lora_rank % self.o_num_groups != 0:
            raise ValueError(
                f"o_num_groups ({self.o_num_groups}) must divide num_heads ({self.num_heads}) "
                f"and o_lora_rank ({self.o_lora_rank})."
            )

        self.q_a_proj = nn.Linear(self.hidden_size, self.q_lora_rank, bias=False)
        self.q_a_layernorm = DeepSeekRMSNorm(self.q_lora_rank, eps=config.rms_norm_eps)
        self.q_b_proj = nn.Linear(self.q_lora_rank, self.num_heads * self.qk_head_dim, bias=False)

        # Single compressed KV + decoupled RoPE projection (`512 + 64 = 576`)
        self.kv_a_proj_with_mqa = nn.Linear(self.hidden_size, self.kv_latent_dim + self.rope_dim, bias=False)
        self.kv_a_layernorm = DeepSeekRMSNorm(self.kv_latent_dim, eps=config.rms_norm_eps)

        # Grouped low-rank output compression: per group `(heads_per_group * kv_latent_dim) -> (o_lora_rank // groups)`
        heads_per_grp = self.num_heads // self.o_num_groups
        rank_per_grp = self.o_lora_rank // self.o_num_groups
        self.o_group_weight = nn.Parameter(
            torch.empty(self.o_num_groups, rank_per_grp, heads_per_grp * self.kv_latent_dim)
        )
        nn.init.normal_(self.o_group_weight, mean=0.0, std=config.initializer_range)
        self.o_b_proj = nn.Linear(self.o_lora_rank, self.hidden_size, bias=False)

    def _project_kv(self, states: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        raw = self.kv_a_proj_with_mqa(states)
        c_kv, k_rope = raw.split([self.kv_latent_dim, self.rope_dim], dim=-1)
        return self.kv_a_layernorm(c_kv), k_rope

    def forward(
        self,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
    ) -> torch.Tensor:
        bsz, q_len, _ = hidden_states.shape
        ctx_len = target_hidden_states.shape[1]

        q_raw = self.q_b_proj(self.q_a_layernorm(self.q_a_proj(hidden_states)))
        q_raw = q_raw.view(bsz, q_len, self.num_heads, self.qk_head_dim).transpose(1, 2)
        q_nope, q_rope = q_raw.split([self.kv_latent_dim, self.rope_dim], dim=-1)

        c_ctx, kr_ctx = self._project_kv(target_hidden_states)
        c_dft, kr_dft = self._project_kv(hidden_states)
        c_all = torch.cat([c_ctx, c_dft], dim=1).unsqueeze(1)   # [B, 1, ctx+q, 512]
        kr_all = torch.cat([kr_ctx, kr_dft], dim=1).unsqueeze(1)  # [B, 1, ctx+q, 64]

        cos, sin = position_embeddings
        q_rope, kr_all = apply_decoupled_rope(q_rope, kr_all, cos, sin)

        q = torch.cat([q_nope, q_rope], dim=-1)                 # [B, H, q, 576]
        k = torch.cat([c_all, kr_all], dim=-1)                  # [B, 1, ctx+q, 576]
        # Pad V from 512 -> 576 with zeros so fused SDPA / FlexAttention kernels run in 1 pass, then slice [:512]
        v = F.pad(c_all, (0, self.rope_dim))                    # [B, 1, ctx+q, 576]

        if past_key_values is not None:
            k, v = past_key_values.update(k, v, self.layer_idx)

        kv_len = k.size(-2)
        attn_impl = str(getattr(self.config, "_attn_implementation", "sdpa"))

        if attn_impl == "flex_attention" and attention_mask is not None and not isinstance(attention_mask, torch.Tensor):
            k_exp = k.expand(bsz, self.num_heads, kv_len, self.qk_head_dim)
            v_exp = v.expand(bsz, self.num_heads, kv_len, self.qk_head_dim)
            attn_out = flex_attention(q, k_exp, v_exp, block_mask=attention_mask, scale=self.scaling)
        else:
            if attention_mask is None and self.sliding_window > 0:
                # Single-block inference mask: bidirectional within draft block `q_len`, SWA-128 on context
                q_pos = (kv_len - q_len) + torch.arange(q_len, device=q.device)[:, None]
                k_pos = torch.arange(kv_len, device=q.device)[None, :]
                in_draft_block = k_pos >= (kv_len - q_len)
                in_ctx_window = (k_pos < (kv_len - q_len)) & ((kv_len - q_len - k_pos) <= self.sliding_window)
                vis = (in_draft_block | in_ctx_window)[None, None]
                attention_mask = torch.zeros((1, 1, q_len, kv_len), device=q.device, dtype=q.dtype)
                attention_mask.masked_fill_(~vis, torch.finfo(q.dtype).min)

            k_exp = k.expand(bsz, self.num_heads, kv_len, self.qk_head_dim)
            v_exp = v.expand(bsz, self.num_heads, kv_len, self.qk_head_dim)
            attn_out = F.scaled_dot_product_attention(
                q, k_exp, v_exp, attn_mask=attention_mask, scale=self.scaling
            )

        # Slice back shared 512-dim KV latent output and apply 8-group low-rank O projection
        latent_out = attn_out[..., : self.kv_latent_dim].transpose(1, 2).contiguous()  # [B, q, H, 512]
        grouped = latent_out.view(bsz, q_len, self.o_num_groups, -1)                   # [B, q, G, (H/G)*512]
        o_low = torch.einsum("bqgi,goi->bqgo", grouped, self.o_group_weight).reshape(bsz, q_len, self.o_lora_rank)
        return self.o_b_proj(o_low)


class DeepSeekSwiGLUMLP(nn.Module):
    def __init__(self, hidden_size: int, intermediate_size: int) -> None:
        super().__init__()
        self.gate_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.up_proj = nn.Linear(hidden_size, intermediate_size, bias=False)
        self.down_proj = nn.Linear(intermediate_size, hidden_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(F.silu(self.gate_proj(x)) * self.up_proj(x))


class DeepSeekV41MoEFFN(nn.Module):
    """
    Native DSpark MoE FFN (`128` routed experts at top-3 + `1` shared expert, `moe_intermediate_size=2304`)
    with auxiliary-loss-free bias load balancing.
    """

    def __init__(self, config: DeepSeekV41DSparkConfig) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.num_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.routed_scale = float(config.routed_scaling_factor)

        self.gate = nn.Linear(self.hidden_size, self.num_experts, bias=False)
        self.register_buffer("e_score_correction_bias", torch.zeros(self.num_experts))

        self.experts = nn.ModuleList(
            [
                DeepSeekSwiGLUMLP(self.hidden_size, int(config.moe_intermediate_size))
                for _ in range(self.num_experts)
            ]
        )
        self.shared_experts = (
            DeepSeekSwiGLUMLP(
                self.hidden_size,
                int(config.moe_intermediate_size) * int(config.num_shared_experts),
            )
            if int(config.num_shared_experts) > 0
            else None
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        flat_x = x.reshape(-1, self.hidden_size)

        scores = torch.sigmoid(self.gate(flat_x).float())
        biased_scores = scores + self.e_score_correction_bias.unsqueeze(0)
        _, topk_idx = torch.topk(biased_scores, k=self.top_k, dim=-1, sorted=False)
        topk_weights = scores.gather(-1, topk_idx)
        topk_weights = (topk_weights / topk_weights.sum(dim=-1, keepdim=True).clamp_min(1e-6)) * self.routed_scale
        topk_weights = topk_weights.to(flat_x.dtype)

        routed_out = torch.zeros_like(flat_x)
        for slot in range(self.top_k):
            expert_ids = topk_idx[:, slot]
            slot_w = topk_weights[:, slot : slot + 1]
            for e_id in expert_ids.unique().tolist():
                mask = expert_ids == int(e_id)
                routed_out[mask] = routed_out[mask] + slot_w[mask] * self.experts[int(e_id)](flat_x[mask])

        if self.shared_experts is not None:
            routed_out = routed_out + self.shared_experts(flat_x)
        return routed_out.view(orig_shape)


class DeepSeekV41DSparkDecoderLayer(nn.Module):
    def __init__(self, config: DeepSeekV41DSparkConfig, layer_idx: int) -> None:
        super().__init__()
        self.input_layernorm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.self_attn = DeepSeekV41MLASWAAttention(config, layer_idx=layer_idx)
        self.post_attention_layernorm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        if config.ffn_type == "moe":
            self.mlp: nn.Module = DeepSeekV41MoEFFN(config)
        elif config.ffn_type == "dense":
            self.mlp = DeepSeekSwiGLUMLP(int(config.hidden_size), int(config.intermediate_size))
        else:
            raise ValueError(f"Unsupported ffn_type: {config.ffn_type!r} (expected 'moe' or 'dense')")

    def forward(
        self,
        *,
        hidden_states: torch.Tensor,
        target_hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Cache] = None,
    ) -> torch.Tensor:
        residual = hidden_states
        hidden_states = self.self_attn(
            hidden_states=self.input_layernorm(hidden_states),
            target_hidden_states=target_hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            past_key_values=past_key_value,
        )
        hidden_states = residual + hidden_states
        return hidden_states + self.mlp(self.post_attention_layernorm(hidden_states))


class DeepSeekV41DSparkModel(PreTrainedModel):
    """
    DeepSeek-V4.1-Flash (1214) DSpark Semi-Autoregressive Speculative Draft Model (`arXiv:2607.05147`):
      - Taps 3 upper decoder layers (`[36, 37, 38]` post-layer = layer inputs `37, 38, 39` mean of 4 mHC streams),
        fuses via `fc` (`3 * 5120 -> 5120`) + `hidden_norm`, and injects into each draft layer's MLA-SWA-128 KV cache.
      - Proposes `block_size` (default `5`) tokens per step using slot 0 = verified anchor + `block_size - 1`
        noise tokens (`mask_token_id = 128799`), refined sequentially by a rank-256 `MarkovHead` (`vanilla` /
        `gated` / `rnn`) and gated dynamically by `AcceptRatePredictor` (`confidence_head`).
    """

    config_class = DeepSeekV41DSparkConfig
    _no_split_modules = ["DeepSeekV41DSparkDecoderLayer"]

    def __init__(self, config: DeepSeekV41DSparkConfig) -> None:
        super().__init__(config)
        self.config = config
        self.target_layer_ids = [int(x) for x in config.target_layer_ids]
        self.block_size = int(config.block_size)
        self.mask_token_id = int(config.mask_token_id)
        self.num_anchors = int(config.num_anchors)
        self.sliding_window = int(config.sliding_window)

        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        self.set_embedding_head_trainable(False)

        self.layers = nn.ModuleList(
            [DeepSeekV41DSparkDecoderLayer(config, i) for i in range(config.num_hidden_layers)]
        )
        self.norm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.rotary_emb = DecoupledRotaryEmbedding(config.qk_rope_head_dim, theta=config.rope_theta)
        self.fc = nn.Linear(len(self.target_layer_ids) * config.hidden_size, config.hidden_size, bias=False)
        self.hidden_norm = DeepSeekRMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        self.markov_head = build_markov_head(config)
        self.enable_confidence_head = bool(config.enable_confidence_head)
        self.confidence_head_with_markov = bool(
            config.enable_confidence_head and config.confidence_head_with_markov and self.markov_head is not None
        )
        self.confidence_head: Optional[AcceptRatePredictor] = None
        if self.enable_confidence_head:
            in_dim = int(config.hidden_size) + (int(config.markov_rank) if self.confidence_head_with_markov else 0)
            self.confidence_head = AcceptRatePredictor(input_dim=in_dim)

        self.post_init()

    def _init_weights(self, module: nn.Module) -> None:
        std = float(self.config.initializer_range)
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=std)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            nn.init.normal_(module.weight, mean=0.0, std=std)

    def initialize_embeddings_and_head(
        self,
        *,
        embed_tokens: nn.Module | torch.Tensor,
        lm_head: nn.Module | torch.Tensor,
        freeze: bool = True,
    ) -> None:
        emb_w = embed_tokens.weight if isinstance(embed_tokens, nn.Module) else embed_tokens
        head_w = lm_head.weight if isinstance(lm_head, nn.Module) else lm_head
        with torch.no_grad():
            self.embed_tokens.weight.copy_(emb_w.detach().to(self.embed_tokens.weight.dtype))
            self.lm_head.weight.copy_(head_w.detach().to(self.lm_head.weight.dtype))
        if freeze:
            self.set_embedding_head_trainable(False)

    def set_embedding_head_trainable(self, trainable: bool) -> None:
        self.embed_tokens.requires_grad_(trainable)
        self.lm_head.requires_grad_(trainable)

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    def predict_confidence_step(
        self,
        hidden_states: torch.Tensor,
        prev_token_ids: Optional[torch.Tensor] = None,
    ) -> Optional[torch.Tensor]:
        if self.confidence_head is None:
            return None
        if self.confidence_head_with_markov:
            assert self.markov_head is not None and prev_token_ids is not None
            prev_emb = self.markov_head.get_prev_embeddings(prev_token_ids).to(hidden_states.dtype)
            return self.confidence_head(torch.cat([hidden_states, prev_emb], dim=-1)).float()
        return self.confidence_head(hidden_states).float()

    def sample_draft_tokens(
        self,
        base_logits: torch.Tensor,
        *,
        first_prev_token_ids: torch.Tensor,
        temperature: float = 0.0,
        hidden_states: Optional[torch.Tensor] = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, prop_len = base_logits.shape[:2]
        if prop_len == 0:
            return torch.empty(bsz, 0, dtype=torch.long, device=base_logits.device), base_logits
        if self.markov_head is None:
            return sample_tokens(base_logits, temperature), base_logits
        return self.markov_head.sample_block_tokens(
            base_logits,
            first_prev_token_ids=first_prev_token_ids,
            hidden_states=hidden_states,
            temperature=temperature,
        )

    def _forward_backbone(
        self,
        *,
        position_ids: torch.LongTensor,
        noise_embedding: torch.Tensor,
        target_hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Cache] = None,
        use_cache: bool = False,
        **kwargs,
    ) -> torch.Tensor:
        del use_cache, kwargs
        hidden_states = noise_embedding
        fused_target = self.hidden_norm(self.fc(target_hidden_states))
        pos_emb = self.rotary_emb(hidden_states, position_ids)
        for layer in self.layers:
            hidden_states = layer(
                hidden_states=hidden_states,
                target_hidden_states=fused_target,
                position_embeddings=pos_emb,
                attention_mask=attention_mask,
                past_key_value=past_key_values,
            )
        return self.norm(hidden_states)

    def forward(
        self,
        input_ids: torch.Tensor,
        target_hidden_states: torch.Tensor,
        loss_mask: torch.Tensor,
        target_last_hidden_states: Optional[torch.Tensor] = None,
    ) -> DSparkForwardOutput:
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
        ctx_pos = torch.arange(seq_len, device=device).unsqueeze(0).expand(bsz, -1)
        dft_pos = create_position_ids(anchor_positions, self.block_size)
        full_pos = torch.cat([ctx_pos, dft_pos], dim=1)

        attn_impl = str(getattr(self.config, "_attn_implementation", "flex_attention"))
        if attn_impl == "flex_attention":
            attn_mask = create_dsv41_dspark_block_mask(
                anchor_positions=anchor_positions,
                block_keep_mask=block_keep_mask,
                seq_len=seq_len,
                block_size=self.block_size,
                sliding_window=self.sliding_window,
                device=device,
            )
        else:
            num_b = anchor_positions.size(1)
            q_len = num_b * self.block_size
            kv_len = seq_len + q_len
            q_idx = torch.arange(q_len, device=device).view(1, 1, q_len, 1)
            kv_idx = torch.arange(kv_len, device=device).view(1, 1, 1, kv_len)
            q_blk = q_idx // self.block_size
            anc = anchor_positions.gather(1, q_blk.view(1, -1).expand(bsz, -1)).view(bsz, 1, q_len, 1)
            keep = block_keep_mask.gather(1, q_blk.view(1, -1).expand(bsz, -1)).view(bsz, 1, q_len, 1)
            m_ctx = (kv_idx < seq_len) & (kv_idx < anc) & ((anc - kv_idx) <= self.sliding_window)
            m_dft = (kv_idx >= seq_len) & (q_blk == ((kv_idx - seq_len).clamp_min(0) // self.block_size))
            vis = torch.where(keep, (m_ctx | m_dft) & keep, kv_idx == 0)
            attn_mask = torch.zeros((bsz, 1, q_len, kv_len), device=device, dtype=noise_embedding.dtype)
            attn_mask.masked_fill_(~vis, torch.finfo(noise_embedding.dtype).min)

        out_hidden = self._forward_backbone(
            position_ids=full_pos,
            noise_embedding=noise_embedding,
            target_hidden_states=target_hidden_states,
            attention_mask=attn_mask,
        )

        num_blocks = anchor_positions.size(1)
        out_4d = out_hidden.reshape(bsz, num_blocks, self.block_size, -1)

        label_offsets = torch.arange(1, self.block_size + 1, device=device).view(1, 1, -1)
        label_indices = anchor_positions.unsqueeze(-1) + label_offsets
        safe_labels = torch.where(
            block_keep_mask.unsqueeze(-1),
            label_indices.clamp(max=seq_len - 1),
            torch.zeros_like(label_indices),
        )
        target_ids = torch.gather(input_ids.unsqueeze(1).expand(-1, num_blocks, -1), 2, safe_labels)

        aligned_target_logits = None
        if target_last_hidden_states is not None:
            pred_idx = (safe_labels - 1).clamp(min=0)
            aligned_th = torch.gather(
                target_last_hidden_states.unsqueeze(1).expand(-1, num_blocks, -1, -1),
                2,
                pred_idx.unsqueeze(-1).expand(-1, -1, -1, target_last_hidden_states.size(-1)),
            )
            aligned_target_logits = self.compute_logits(aligned_th)

        eval_mask = build_eval_mask(
            seq_len=seq_len,
            loss_mask=loss_mask,
            label_indices=label_indices,
            safe_label_indices=safe_labels,
            block_keep_mask=block_keep_mask,
        )
        anchor_toks = torch.gather(input_ids, 1, anchor_positions)
        prev_toks = torch.cat([anchor_toks.unsqueeze(-1), target_ids[:, :, :-1]], dim=-1)

        draft_logits = self.compute_logits(out_hidden).reshape(bsz, num_blocks, self.block_size, -1)
        if self.markov_head is not None:
            draft_logits = self.markov_head.apply_block_logits(
                draft_logits,
                token_ids=prev_toks,
                hidden_states=out_4d,
            )

        log_sampler_stats(
            seq_len=seq_len,
            loss_mask=loss_mask,
            block_keep_mask=block_keep_mask,
            eval_mask=eval_mask,
            block_size=self.block_size,
            num_anchors=self.num_anchors,
        )

        conf_pred = self.predict_confidence_step(out_4d, prev_token_ids=prev_toks)
        return DSparkForwardOutput(
            draft_logits=draft_logits,
            target_ids=target_ids,
            eval_mask=eval_mask,
            block_keep_mask=block_keep_mask,
            confidence_pred=conf_pred,
            aligned_target_logits=aligned_target_logits,
        )


__all__ = [
    "DeepSeekRMSNorm",
    "DeepSeekSwiGLUMLP",
    "DeepSeekV41DSparkDecoderLayer",
    "DeepSeekV41DSparkModel",
    "DeepSeekV41MLASWAAttention",
    "DeepSeekV41MoEFFN",
    "create_dsv41_dspark_block_mask",
]

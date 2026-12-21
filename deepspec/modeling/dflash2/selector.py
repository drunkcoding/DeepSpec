"""Predecessor-conditioned Top-K Candidate Selector (standard bilinear + optional DeepSpec RNN state)."""

from __future__ import annotations

import torch
from torch import nn

from deepspec.utils.sampling import logits_to_probs, sample_from_probs


class CandidateSelector(nn.Module):
    """
    Standard DFlash2 rank-R predecessor-conditioned Top-K path selector.

    Scores unary Top-K candidates at slot `t` conditioned on predecessor token `a`:
      `S_t(a, b) = U_t(b) + <A(a) * H(h_t), B(b)>`

    Tensor names match `RadixArk/Qwen4-35B-A3B-Dflash2` (with `.weight` stripped on export):
      - `predecessor_codebook`     : `nn.Embedding(vocab_size, rank)`
      - `successor_codebook`       : `nn.Embedding(vocab_size, rank)` (zero-initialized)
      - `hidden_projection.weight` : `(rank, hidden_size)`
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        selector_rank: int = 256,
        selector_top_k: int = 16,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.rank = int(selector_rank)
        self.top_k = int(selector_top_k)
        self.selector_type = "standard"

        self.predecessor_codebook = nn.Embedding(self.vocab_size, self.rank)
        self.successor_codebook = nn.Embedding(self.vocab_size, self.rank)
        self.hidden_projection = nn.Linear(self.hidden_size, self.rank, bias=False)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        with torch.no_grad():
            nn.init.normal_(self.predecessor_codebook.weight, mean=0.0, std=0.02)
            # Zero-initialize successor codebook so step 0 preserves exact unary DFlash scores
            nn.init.zeros_(self.successor_codebook.weight)
            nn.init.normal_(self.hidden_projection.weight, mean=0.0, std=0.02)

    def forward_train(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_token_ids: torch.Tensor,
        *,
        stop_gradient: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Compute teacher-forced K-way transition scores for training.

        Args:
            unary_logits  : `[B, num_anchors, proposal_len, V]`
            hidden_states : `[B, num_anchors, proposal_len, H]`
            prev_token_ids: `[B, num_anchors, proposal_len]` (anchor at slot 0, gold_{t-1} after)
            stop_gradient : If True, detach unary logits and backbone hidden states from selector CE.

        Returns:
            selector_scores : `[B, num_anchors, proposal_len, K]` (float32)
            candidate_ids   : `[B, num_anchors, proposal_len, K]` (int64)
        """
        u_in = unary_logits.detach() if stop_gradient else unary_logits
        h_in = hidden_states.detach() if stop_gradient else hidden_states

        k = min(self.top_k, u_in.size(-1))
        unary_topk, candidate_ids = torch.topk(u_in.float(), k, dim=-1, sorted=False)

        h_proj = self.hidden_projection(h_in).float()
        pred_emb = self.predecessor_codebook(prev_token_ids.long()).float()
        succ_emb = self.successor_codebook(candidate_ids).float()

        transition_delta = torch.einsum("bntr,bntkr->bntk", pred_emb * h_proj, succ_emb)
        return unary_topk + transition_delta, candidate_ids

    @torch.no_grad()
    def select_block(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_ids: torch.Tensor,
        *,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Sequential path walk across unary Top-K candidates for inference & BaseEvaluator.

        Args:
            unary_logits  : `[B, proposal_len, V]`
            hidden_states : `[B, proposal_len, H]`
            anchor_ids    : `[B]`
            temperature   : `0.0` for greedy, `> 0.0` for lossless rejection sampling

        Returns:
            selected_tokens : `[B, proposal_len]`
            full_draft_probs: `[B, proposal_len, V]` (exact K-supported proposal distribution `q`)
        """
        bsz, prop_len, vocab = unary_logits.shape
        k = min(self.top_k, vocab)
        unary_topk, candidates = torch.topk(unary_logits.float(), k, dim=-1, sorted=False)
        h_proj = self.hidden_projection(hidden_states).float()

        predecessor = anchor_ids.long()
        chosen_tokens: list[torch.Tensor] = []
        full_probs = torch.zeros(
            (bsz, prop_len, vocab),
            device=unary_logits.device,
            dtype=torch.float32,
        )

        for pos in range(prop_len):
            pred_emb = self.predecessor_codebook(predecessor).float()
            succ_emb = self.successor_codebook(candidates[:, pos]).float()
            scores = unary_topk[:, pos] + torch.einsum(
                "br,bkr->bk",
                pred_emb * h_proj[:, pos],
                succ_emb,
            )
            step_q = logits_to_probs(scores.unsqueeze(1), float(temperature)).squeeze(1)
            if temperature <= 0.0:
                chosen_k_idx = torch.argmax(scores, dim=-1, keepdim=True)
            else:
                chosen_k_idx = sample_from_probs(step_q.unsqueeze(1))
            predecessor = candidates[:, pos].gather(-1, chosen_k_idx).squeeze(-1)
            chosen_tokens.append(predecessor)
            full_probs[:, pos, :].scatter_(-1, candidates[:, pos], step_q)

        return torch.stack(chosen_tokens, dim=1), full_probs


class RNNTopKSelector(CandidateSelector):
    """
    DeepSpec + DFlash2 Hybrid: Replaces memoryless 1st-order `A(prev) * H(h_t)` with
    DeepSpec's GRU-like intra-block recurrent state `s_t` (`markov_head.RNNHead`) while
    scoring only DFlash2's Top-K candidates (`15,520x` cheaper than full 248K vocab projection).
    """

    def __init__(
        self,
        *,
        vocab_size: int,
        hidden_size: int,
        selector_rank: int = 256,
        selector_top_k: int = 16,
    ) -> None:
        super().__init__(
            vocab_size=vocab_size,
            hidden_size=hidden_size,
            selector_rank=selector_rank,
            selector_top_k=selector_top_k,
        )
        self.selector_type = "rnn"
        self.joint_proj = nn.Linear(
            2 * self.rank + self.hidden_size,
            3 * self.rank,
        )

    def _rnn_step(
        self,
        state: torch.Tensor,
        prev_emb: torch.Tensor,
        h_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        z = torch.cat([state, prev_emb, h_t], dim=-1)
        gate_raw, cand_raw, out_raw = self.joint_proj(z).chunk(3, dim=-1)
        gate = torch.sigmoid(gate_raw)
        new_state = gate * state + (1.0 - gate) * torch.tanh(cand_raw)
        ctx_vec = torch.tanh(out_raw)
        return new_state, ctx_vec

    def forward_train(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        prev_token_ids: torch.Tensor,
        *,
        stop_gradient: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        u_in = unary_logits.detach() if stop_gradient else unary_logits
        h_in = hidden_states.detach() if stop_gradient else hidden_states

        k = min(self.top_k, u_in.size(-1))
        unary_topk, candidate_ids = torch.topk(u_in.float(), k, dim=-1, sorted=False)

        bsz, n_blk, prop_len, _ = h_in.shape
        state = torch.zeros(
            (bsz, n_blk, self.rank),
            device=h_in.device,
            dtype=h_in.dtype,
        )
        ctx_steps: list[torch.Tensor] = []
        for pos in range(prop_len):
            prev_emb = self.predecessor_codebook(prev_token_ids[:, :, pos].long()).to(h_in.dtype)
            state, ctx_vec = self._rnn_step(state, prev_emb, h_in[:, :, pos, :])
            ctx_steps.append(ctx_vec.float())

        ctx_all = torch.stack(ctx_steps, dim=2)  # [B, N, P, R]
        succ_emb = self.successor_codebook(candidate_ids).float()
        transition_delta = torch.einsum("bntr,bntkr->bntk", ctx_all, succ_emb)
        return unary_topk + transition_delta, candidate_ids

    @torch.no_grad()
    def select_block(
        self,
        unary_logits: torch.Tensor,
        hidden_states: torch.Tensor,
        anchor_ids: torch.Tensor,
        *,
        temperature: float = 0.0,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        bsz, prop_len, vocab = unary_logits.shape
        k = min(self.top_k, vocab)
        unary_topk, candidates = torch.topk(unary_logits.float(), k, dim=-1, sorted=False)

        state = torch.zeros((bsz, self.rank), device=hidden_states.device, dtype=hidden_states.dtype)
        predecessor = anchor_ids.long()
        chosen_tokens: list[torch.Tensor] = []
        full_probs = torch.zeros((bsz, prop_len, vocab), device=unary_logits.device, dtype=torch.float32)

        for pos in range(prop_len):
            prev_emb = self.predecessor_codebook(predecessor).to(hidden_states.dtype)
            state, ctx_vec = self._rnn_step(state, prev_emb, hidden_states[:, pos, :])
            succ_emb = self.successor_codebook(candidates[:, pos]).float()
            scores = unary_topk[:, pos] + torch.einsum("br,bkr->bk", ctx_vec.float(), succ_emb)
            step_q = logits_to_probs(scores.unsqueeze(1), float(temperature)).squeeze(1)
            if temperature <= 0.0:
                chosen_k_idx = torch.argmax(scores, dim=-1, keepdim=True)
            else:
                chosen_k_idx = sample_from_probs(step_q.unsqueeze(1))
            predecessor = candidates[:, pos].gather(-1, chosen_k_idx).squeeze(-1)
            chosen_tokens.append(predecessor)
            full_probs[:, pos, :].scatter_(-1, candidates[:, pos], step_q)

        return torch.stack(chosen_tokens, dim=1), full_probs


def build_candidate_selector(config) -> CandidateSelector:
    selector_type = str(getattr(config, "selector_type", "standard")).lower()
    kwargs = dict(
        vocab_size=int(config.vocab_size),
        hidden_size=int(config.hidden_size),
        selector_rank=int(getattr(config, "selector_rank", 256)),
        selector_top_k=int(getattr(config, "selector_top_k", 16)),
    )
    if selector_type == "standard":
        return CandidateSelector(**kwargs)
    if selector_type == "rnn":
        return RNNTopKSelector(**kwargs)
    raise ValueError(f"Unsupported selector_type: {selector_type!r}")


__all__ = [
    "CandidateSelector",
    "RNNTopKSelector",
    "build_candidate_selector",
]

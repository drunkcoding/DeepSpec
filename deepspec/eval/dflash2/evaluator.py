"""Native DeepSpec BaseEvaluator for Qwen3/Qwen4 DFlash2 checkpoints (training & 81-tensor serving)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import random
from types import SimpleNamespace

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

from deepspec.data.parser import encode_chat_messages
from deepspec.eval.base_evaluator import (
    BaseEvaluator,
    DraftProposal,
    VerificationResult,
    assert_no_final_target_layer,
    generate_decoding_sample,
    load_and_process_dataset,
    resolve_stop_token_ids,
)
from deepspec.eval.dspark.confidence_head import ConfidenceHeadRecorder
from deepspec.modeling.dflash2 import Qwen3DFlash2Model
from deepspec.modeling.dspark.common import extract_context_feature
from deepspec.utils import jsonable, seed_all


CONFIDENCE_NUM_BINS = 20
CONFIDENCE_NUM_FINE_BINS = 1000


@dataclass
class DFlash2DraftProposal(DraftProposal):
    confidence_logits: torch.Tensor | None = None


def _confident_prefix_len(conf_logits: torch.Tensor, max_len: int, threshold: float) -> int:
    if threshold <= 0.0:
        return int(max_len)
    below = conf_logits.sigmoid() < threshold
    if not bool(below[0].any().item()):
        return int(max_len)
    return int(torch.nonzero(below[0], as_tuple=False)[0].item())


class Qwen3DFlash2Evaluator(BaseEvaluator):
    """
    Evaluates either a DeepSpec `step_*` checkpoint OR an official 81-tensor serving checkpoint
    (such as `RadixArk/Qwen4-35B-A3B-Dflash2`, where `embed_tokens` and `lm_head` are borrowed
    directly from `self.target_model` at runtime).
    """

    EVAL_ATTN_IMPLEMENTATION = "sdpa"
    draft_model_cls = Qwen3DFlash2Model

    def __init__(self, local_rank: int, args):
        super().__init__(local_rank, args)
        self.confidence_head_recorder = self._build_confidence_recorder()

    @property
    def max_proposal_tokens(self) -> int:
        # block_size = 8 comprises 1 anchor + 7 proposals
        return int(self.draft_model.proposal_len)

    def _build_confidence_recorder(self) -> ConfidenceHeadRecorder | None:
        if self.draft_model.confidence_head is None:
            return None
        if float(getattr(self.args, "confidence_threshold", 0.0)) != 0.0:
            return None
        artifact_root = None
        if self.args.tensorboard_dir is not None:
            artifact_root = Path(self.args.tensorboard_dir) / "artifacts" / f"step_{self.args.step}"
        return ConfidenceHeadRecorder(
            device=self.device,
            max_proposal_tokens=self.max_proposal_tokens,
            num_bins=CONFIDENCE_NUM_BINS,
            num_fine_bins=CONFIDENCE_NUM_FINE_BINS,
            draft_name_or_path=self.args.draft_name_or_path,
            tensorboard_dir=self.args.tensorboard_dir,
            step=self.args.step,
            artifact_root=artifact_root,
        )

    def build_models(self):
        target_model = AutoModelForCausalLM.from_pretrained(
            self.args.target_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation=self.EVAL_ATTN_IMPLEMENTATION,
            trust_remote_code=True,
        ).to(device=self.device).eval()

        draft_model = self.draft_model_cls.from_pretrained(
            self.args.draft_name_or_path,
            dtype=torch.bfloat16,
            attn_implementation=self.EVAL_ATTN_IMPLEMENTATION,
        ).to(self.device).eval()

        # Always synchronize frozen embeddings & LM head from target model (required for 81-tensor checkpoints)
        draft_model.initialize_embeddings_and_head(
            embed_tokens=target_model.get_input_embeddings(),
            lm_head=target_model.get_output_embeddings(),
            freeze=True,
        )
        assert_no_final_target_layer(target_model, draft_model.target_layer_ids)
        tokenizer = AutoTokenizer.from_pretrained(self.args.target_name_or_path, trust_remote_code=True)
        return target_model, draft_model, tokenizer

    def run_dataset(self, *, dataset_name: str, max_samples: int | None):
        seed_all(int(self.args.seed))
        dataset = load_and_process_dataset(dataset_name)
        if max_samples is not None and len(dataset) > max_samples:
            rng = random.Random(int(self.args.seed))
            dataset = list(dataset)
            rng.shuffle(dataset)
            dataset = dataset[:max_samples]

        enable_thinking = bool(getattr(self.args, "enable_thinking", False))
        stop_token_ids = resolve_stop_token_ids(self.target_model, self.tokenizer)
        responses = []
        for idx in range(self.global_rank, len(dataset), self.world_size):
            seed_all(int(self.args.seed) + idx)
            instance = dataset[idx]
            messages = [{"role": "user", "content": instance["turns"][0]}]
            input_ids = encode_chat_messages(
                self.tokenizer,
                messages,
                add_generation_prompt=True,
                enable_thinking=enable_thinking,
            ).to(self.device)
            responses.append(
                self.generate_one_sample(
                    input_ids=input_ids,
                    stop_token_ids=stop_token_ids,
                )
            )
        return responses

    def _init_context(self, *, initial_output, **kwargs) -> SimpleNamespace:
        return SimpleNamespace(
            past_key_values_draft=DynamicCache(),
            target_hidden_states=extract_context_feature(
                initial_output.hidden_states,
                self.draft_model.target_layer_ids,
            ),
        )

    def _propose(
        self,
        *,
        context: SimpleNamespace,
        output_ids: torch.Tensor,
        position_ids: torch.Tensor,
        start: int,
        stop_token_ids: list[int] | None = None,
    ) -> DFlash2DraftProposal:
        del stop_token_ids
        model = self.draft_model
        draft_input_ids = torch.full(
            (output_ids.size(0), model.block_size),
            int(model.mask_token_id),
            dtype=torch.long,
            device=output_ids.device,
        )
        draft_input_ids[:, 0] = output_ids[:, start]

        selected_tokens, draft_probs, conf_logits = model.propose_block(
            draft_input_ids=draft_input_ids,
            position_ids=position_ids,
            target_hidden_states=context.target_hidden_states,
            past_key_values_draft=context.past_key_values_draft,
            start=start,
            temperature=float(self.args.temperature),
            embed_tokens=self.target_model.get_input_embeddings(),
            output_head=self.target_model.get_output_embeddings(),
        )

        prop_count = self.max_proposal_tokens
        if conf_logits is not None:
            prop_count = _confident_prefix_len(
                conf_logits,
                max_len=self.max_proposal_tokens,
                threshold=float(getattr(self.args, "confidence_threshold", 0.0)),
            )
        if prop_count == 0:
            return DFlash2DraftProposal(
                draft_token_count=0,
                verify_input_ids=draft_input_ids[:, :1],
                draft_probs=None,
                confidence_logits=None,
            )

        verify_ids = torch.cat([draft_input_ids[:, :1], selected_tokens[:, :prop_count]], dim=1)
        return DFlash2DraftProposal(
            draft_token_count=prop_count,
            verify_input_ids=verify_ids,
            draft_probs=draft_probs[:, :prop_count, :],
            confidence_logits=conf_logits[:, :prop_count] if conf_logits is not None else None,
        )

    def _update(self, context: SimpleNamespace, verification: VerificationResult) -> None:
        verified_th = extract_context_feature(
            verification.target_output.hidden_states,
            self.draft_model.target_layer_ids,
        )
        context.target_hidden_states = verified_th[:, : verification.accepted_draft_tokens + 1, :]

    def _post_verify(self, proposal: DraftProposal, verification: VerificationResult) -> None:
        if self.confidence_head_recorder is None:
            return
        assert isinstance(proposal, DFlash2DraftProposal)
        self.confidence_head_recorder.observe(proposal=proposal, verification=verification)

    def generate_one_sample(self, *, input_ids: torch.Tensor, stop_token_ids: list[int] | None):
        return generate_decoding_sample(
            target_model=self.target_model,
            input_ids=input_ids,
            max_new_tokens=int(self.args.max_new_tokens),
            max_proposal_tokens=self.max_proposal_tokens,
            temperature=float(self.args.temperature),
            stop_token_ids=stop_token_ids,
            init_context=self._init_context,
            propose=self._propose,
            update=self._update,
            post_verify=self._post_verify,
        )

    def evaluate(self) -> None:
        for dataset_name, max_samples in self.tasks:
            if self.confidence_head_recorder is not None:
                self.confidence_head_recorder.start()
            responses = self.run_dataset(dataset_name=dataset_name, max_samples=max_samples)
            metric_summary = self.allreduce_response_metrics(responses)
            conf_row = (
                self.confidence_head_recorder.finish(
                    dataset_name=dataset_name,
                    metric_summary=metric_summary,
                )
                if self.confidence_head_recorder is not None
                else None
            )
            metrics_row = self.record_dataset_metrics(
                dataset_name=dataset_name,
                metric_summary=metric_summary,
            )
            if metrics_row is not None and conf_row is not None:
                self.confidence_head_recorder.report_dataset(
                    metrics_row=metrics_row,
                    confidence_row=conf_row,
                    args_payload=jsonable(vars(self.args)),
                    tasks=self.tasks,
                )
        self.report_results()

    def log_tensorboard(self) -> None:
        super().log_tensorboard()
        if self.confidence_head_recorder is not None:
            self.confidence_head_recorder.log_tensorboard()

    def print_results(self) -> None:
        super().print_results()
        if self.confidence_head_recorder is not None:
            self.confidence_head_recorder.print_results()


__all__ = [
    "DFlash2DraftProposal",
    "Qwen3DFlash2Evaluator",
]

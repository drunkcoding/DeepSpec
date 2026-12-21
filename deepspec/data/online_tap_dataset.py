"""Zero-disk online target hidden-state streaming dataset for DeepSpec (`OnlineTapDataset`).

Eliminates the 38-73 TiB offline `CacheDataset` disk requirement for large MoE verifiers
such as `Qwen/Qwen4-35B-A3B` (`RadixArk/Qwen4-35B-A3B-NVFP4`):
- Worker threads in PyTorch `DataLoader` (`num_workers=4`, `prefetch_factor=4`) tokenize
  conversations on the fly and query a live multi-GPU target tap server (`tap_server.py`
  on GPUs 0..3) over HTTP binary tensor framing (or shared-memory IPC on the same host).
- Emits the exact dictionary contract expected by `CacheCollator` and `BaseTrainer`:
  `{"input_ids", "loss_mask", "target_hidden_states", "target_last_hidden_states"}`.
"""

from __future__ import annotations

import io
import json
import struct
import urllib.request
from typing import Any

import numpy as np
import torch

from .jsonl_dataset import JsonLineDataset
from .parser import preprocess_record


ONLINE_TAP_MAGIC = b"DSTAP002"
# Header: 8B magic + uint32 seq_len + uint32 hidden_size + uint32 num_aux_layers
ONLINE_TAP_HEADER = struct.Struct("<8sIII")


def pack_tap_response(
    *,
    target_hidden_states: torch.Tensor,
    target_last_hidden_states: torch.Tensor,
    num_aux_layers: int,
) -> bytes:
    """Serialize `(target_hidden_states [S, L*H], target_last_hidden_states [S, H])` as raw BF16 bytes."""
    th = target_hidden_states.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    tl = target_last_hidden_states.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    seq_len, h_dim = tl.shape
    assert th.shape == (seq_len, num_aux_layers * h_dim), (
        f"Unexpected target_hidden_states shape {tuple(th.shape)} vs {(seq_len, num_aux_layers * h_dim)}"
    )
    header = ONLINE_TAP_HEADER.pack(ONLINE_TAP_MAGIC, int(seq_len), int(h_dim), int(num_aux_layers))
    th_bytes = th.view(torch.uint16).numpy().tobytes()
    tl_bytes = tl.view(torch.uint16).numpy().tobytes()
    return header + th_bytes + tl_bytes


def unpack_tap_response(payload: bytes) -> tuple[torch.Tensor, torch.Tensor]:
    """Deserialize binary BF16 tap payload into `(target_hidden_states, target_last_hidden_states)`."""
    if len(payload) < ONLINE_TAP_HEADER.size:
        raise ValueError(f"Tap response truncated ({len(payload)} bytes)")
    magic, seq_len, h_dim, n_aux = ONLINE_TAP_HEADER.unpack_from(payload, 0)
    if magic != ONLINE_TAP_MAGIC:
        raise ValueError(f"Invalid tap magic {magic!r}, expected {ONLINE_TAP_MAGIC!r}")

    offset = ONLINE_TAP_HEADER.size
    th_u16_count = seq_len * n_aux * h_dim
    tl_u16_count = seq_len * h_dim
    expected_len = offset + (th_u16_count + tl_u16_count) * 2
    if len(payload) != expected_len:
        raise ValueError(f"Tap payload byte mismatch: got {len(payload)}, expected {expected_len}")

    th_arr = np.frombuffer(payload, dtype=np.uint16, count=th_u16_count, offset=offset).copy()
    offset += th_u16_count * 2
    tl_arr = np.frombuffer(payload, dtype=np.uint16, count=tl_u16_count, offset=offset).copy()

    th = torch.from_numpy(th_arr).view(torch.bfloat16).view(seq_len, n_aux * h_dim)
    tl = torch.from_numpy(tl_arr).view(torch.bfloat16).view(seq_len, h_dim)
    return th, tl


def mask_all_but_last_assistant_turn(loss_mask: torch.Tensor) -> torch.Tensor:
    """Keep `loss_mask == 1` strictly on the final contiguous assistant turn (`train_only_last_turn`)."""
    nz = (loss_mask > 0).nonzero(as_tuple=True)[0]
    if nz.numel() == 0:
        return loss_mask
    end_idx = int(nz[-1].item())
    start_idx = end_idx
    while start_idx > 0 and bool(loss_mask[start_idx - 1].item() > 0):
        start_idx -= 1
    out = torch.zeros_like(loss_mask)
    out[start_idx : end_idx + 1] = 1
    return out


def normalize_record_conversations(record: dict[str, Any]) -> dict[str, Any]:
    """Accept either DeepSpec `{"conversations": ...}` or OpenAI `{"messages": ...}` JSONL rows."""
    if "conversations" in record:
        return record
    if "messages" in record:
        out = dict(record)
        out["conversations"] = record["messages"]
        return out
    raise KeyError("JSONL record must contain `conversations` or `messages`.")


class OnlineTapDataset(torch.utils.data.Dataset):
    """
    Streams target hidden-state taps on demand from a live tap server (`tap_server.py`)
    running on dedicated capture GPUs (e.g. GPUs 0..3 on an 8-GPU node).
    """

    def __init__(
        self,
        *,
        data_paths: str | list[str],
        tokenizer: Any,
        chat_template: str,
        max_length: int,
        target_layer_ids: list[int],
        tap_server_host: str = "127.0.0.1",
        tap_server_port: int = 18100,
        tap_server_scheme: str = "http",
        train_only_last_turn: bool = True,
        min_loss_tokens: int = 8,
        timeout_sec: float = 180.0,
    ) -> None:
        super().__init__()
        paths = [data_paths] if isinstance(data_paths, str) else list(data_paths)
        self.raw_dataset = JsonLineDataset(data_paths=paths)
        self.tokenizer = tokenizer
        self.chat_template = str(chat_template)
        self.max_length = int(max_length)
        self.target_layer_ids = [int(x) for x in target_layer_ids]
        self.endpoint = f"{tap_server_scheme}://{tap_server_host}:{int(tap_server_port)}/extract_taps"
        self.train_only_last_turn = bool(train_only_last_turn)
        self.min_loss_tokens = int(min_loss_tokens)
        self.timeout_sec = float(timeout_sec)

    def __len__(self) -> int:
        return len(self.raw_dataset)

    def _query_tap_server(self, input_ids: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        req_body = json.dumps(
            {
                "input_ids": input_ids.tolist(),
                "target_layer_ids": self.target_layer_ids,
            }
        ).encode("utf-8")
        req = urllib.request.Request(
            self.endpoint,
            data=req_body,
            headers={"Content-Type": "application/json", "Accept": "application/octet-stream"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout_sec) as resp:
            raw_bytes = resp.read()
        return unpack_tap_response(raw_bytes)

    def __getitem__(self, index: int) -> dict[str, torch.Tensor]:
        # Retry adjacent sample if a noisy row has fewer than `min_loss_tokens` supervised tokens
        n = len(self.raw_dataset)
        for attempt in range(8):
            cur_idx = (int(index) + attempt) % n
            record = normalize_record_conversations(self.raw_dataset[cur_idx])
            processed = preprocess_record(
                record=record,
                tokenizer=self.tokenizer,
                chat_template=self.chat_template,
                max_length=self.max_length,
            )
            input_ids = processed["input_ids"].to(torch.int32)
            loss_mask = processed["loss_mask"].to(torch.uint8)
            if self.train_only_last_turn:
                loss_mask = mask_all_but_last_assistant_turn(loss_mask)

            if int(loss_mask.sum().item()) >= self.min_loss_tokens and input_ids.numel() >= 16:
                th, tl = self._query_tap_server(input_ids)
                return {
                    "input_ids": input_ids,
                    "loss_mask": loss_mask,
                    "target_hidden_states": th,
                    "target_last_hidden_states": tl,
                }

        raise RuntimeError(
            f"Could not find valid conversation (>= {self.min_loss_tokens} loss tokens) around index {index}"
        )


__all__ = [
    "ONLINE_TAP_HEADER",
    "ONLINE_TAP_MAGIC",
    "OnlineTapDataset",
    "mask_all_but_last_assistant_turn",
    "normalize_record_conversations",
    "pack_tap_response",
    "unpack_tap_response",
]

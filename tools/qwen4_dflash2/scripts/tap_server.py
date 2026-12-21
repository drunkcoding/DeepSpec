#!/usr/bin/env python3
"""
Multi-GPU Binary BF16 Hidden-State Tap Server for DeepSpec `OnlineTapDataset`.

Runs on capture GPUs (e.g. `CUDA_VISIBLE_DEVICES=0,1,2,3` on an 8-GPU node), sharding
`Qwen/Qwen4-35B-A3B` (or `RadixArk/Qwen4-35B-A3B-NVFP4`) across visible GPUs via
`device_map="auto"` and exposing:
  - `GET  /health`       -> `{"status": "ok", "model": ..., "hidden_size": ...}`
  - `POST /extract_taps` -> `DSTAP002` binary BF16 framing (`pack_tap_response`) returning
                            `(target_hidden_states [S, 5*H], target_last_hidden_states [S, H])`
                            using DeepSpec's exact forward-hook convention (`prepare_target_cache.py`).
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import pathlib
import sys
import threading
from typing import Any

import torch
from transformers import AutoModel

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepspec.data.online_tap_dataset import pack_tap_response  # noqa: E402


def _get_target_backbone(target_model: Any) -> Any:
    model_type = str(getattr(target_model.config, "model_type", ""))
    if model_type in ("gemma4", "gemma4_unified"):
        if hasattr(target_model, "language_model"):
            return target_model.language_model
        if hasattr(target_model, "model") and hasattr(target_model.model, "language_model"):
            return target_model.model.language_model
    return getattr(target_model, "model", target_model)


def _first_tensor(output: Any) -> torch.Tensor:
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output and isinstance(output[0], torch.Tensor):
        return output[0]
    raise TypeError(f"Unsupported layer hook output: {type(output)!r}")


class TargetTapExtractor:
    def __init__(self, model_name_or_path: str, attn_impl: str = "sdpa") -> None:
        print(f"[TAP-SERVER] Loading target model `{model_name_or_path}` across visible GPUs...")
        self.model_name = model_name_or_path
        self.model = AutoModel.from_pretrained(
            model_name_or_path,
            dtype=torch.bfloat16,
            device_map="auto",
            attn_implementation=attn_impl,
            trust_remote_code=True,
        ).eval()
        self.backbone = _get_target_backbone(self.model)
        cfg = getattr(self.model.config, "text_config", self.model.config)
        self.hidden_size = int(cfg.hidden_size)
        self.input_device = next(self.backbone.parameters()).device
        self.lock = threading.Lock()
        print(
            f"[TAP-SERVER] Ready (`hidden_size={self.hidden_size}`, "
            f"`num_layers={len(self.backbone.layers)}`, `input_device={self.input_device}`)."
        )

    @torch.inference_mode()
    def extract(self, input_ids_list: list[int], target_layer_ids: list[int]) -> bytes:
        layer_ids = [int(x) for x in target_layer_ids]
        with self.lock:
            input_ids = torch.tensor([input_ids_list], dtype=torch.long, device=self.input_device)
            attention_mask = torch.ones_like(input_ids)
            captured: dict[int, torch.Tensor] = {}
            handles = []

            def make_hook(lid: int):
                def _hook(_mod, _inp, out):
                    captured[lid] = _first_tensor(out).detach()

                return _hook

            try:
                if -1 in layer_ids:
                    handles.append(self.backbone.embed_tokens.register_forward_hook(make_hook(-1)))
                for lid in layer_ids:
                    if lid >= 0:
                        handles.append(self.backbone.layers[lid].register_forward_hook(make_hook(lid)))

                out = self.model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    output_hidden_states=False,
                    use_cache=False,
                )
                last_h = out.last_hidden_state[0].detach().to(device="cpu", dtype=torch.bfloat16)
                tapped = torch.cat(
                    [captured[lid][0].to(device="cpu", dtype=torch.bfloat16) for lid in layer_ids],
                    dim=-1,
                )
            finally:
                for h in handles:
                    h.remove()
                captured.clear()

        return pack_tap_response(
            target_hidden_states=tapped,
            target_last_hidden_states=last_h,
            num_aux_layers=len(layer_ids),
        )


def run_server(args: argparse.Namespace) -> None:
    extractor = TargetTapExtractor(args.model, attn_impl=args.attn_impl)

    class TapRequestHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            if args.verbose:
                super().log_message(fmt, *log_args)

        def do_GET(self) -> None:  # noqa: N802
            if self.path.startswith("/health"):
                body = json.dumps(
                    {
                        "status": "ok",
                        "model": extractor.model_name,
                        "hidden_size": extractor.hidden_size,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404, "Not Found")

        def do_POST(self) -> None:  # noqa: N802
            if not self.path.startswith("/extract_taps"):
                self.send_error(404, "Not Found")
                return
            try:
                content_len = int(self.headers.get("Content-Length", "0"))
                payload = json.loads(self.rfile.read(content_len).decode("utf-8"))
                raw_out = extractor.extract(
                    input_ids_list=payload["input_ids"],
                    target_layer_ids=payload["target_layer_ids"],
                )
                self.send_response(200)
                self.send_header("Content-Type", "application/octet-stream")
                self.send_header("Content-Length", str(len(raw_out)))
                self.end_headers()
                self.wfile.write(raw_out)
            except Exception as exc:
                err_bytes = json.dumps({"error": str(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_bytes)))
                self.end_headers()
                self.wfile.write(err_bytes)

    server = ThreadingHTTPServer((args.host, args.port), TapRequestHandler)
    print(f"[TAP-SERVER] Listening on {args.host}:{args.port} (/health, /extract_taps)")
    server.serve_forever()


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", default="Qwen/Qwen4-35B-A3B")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=18100)
    p.add_argument("--attn-impl", default="sdpa", choices=["sdpa", "flash_attention_2", "eager"])
    p.add_argument("--verbose", action="store_true")
    return p


if __name__ == "__main__":
    run_server(build_parser().parse_args())

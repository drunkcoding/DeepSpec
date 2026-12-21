#!/usr/bin/env python3
"""
`DeepSeek-V4.1-Flash-1214` Hidden-State Tap Extractor (`serve` + `build-rolling-cache` + `self-test`).

Implements the two mandatory V4.1-Flash-1214 hidden-state extraction invariants:
1. Full-Prefill SWA Equivalence (`enable_decoder_swa_bounded_replay = False`):
   SGLang/serving runtimes enable bounded 128-token replay on late decoder layers by default,
   which only computes the final 128 tokens at layers `36..39`. Training taps MUST compute
   full-sequence prefill across all supervised positions.
2. 4-Stream mHC Residual-Mean Fusion at Post-Layers `[36, 37, 38]` (= Layer Inputs `37, 38, 39`):
   `DeepSeek-V4.1-Flash-1214` maintains `4` parallel mHC residual streams (`[B, S, 4, 5120]`).
   DSpark fuses the arithmetic mean across the 4 mHC streams (`h.mean(dim=-2)`) at each of the
   3 tap layers `[36, 37, 38]` plus the final norm output for exact rejection-sampling L1 loss.

Modes:
- `build-rolling-cache`: Single-Node `8x 72GB` workflow — extracts a rolling `20K`-sample
  native DeepSpec `TargetCache` v2 shard (`manifest.json`, `samples.idx`, `shard-*.bin`,
  `~3.05 TiB` at 4096 seq len) using all 8 GPUs + CPU Engram offload (`188.8 GiB` host RAM).
- `serve`: Two-Node (`8+8`) or Colocated workflow — serves `POST /extract_taps` returning
  `DSTAP002` binary BF16 payloads directly to `OnlineTapDataset`.
"""

from __future__ import annotations

import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
import pathlib
import sys
import threading
from typing import Any

import torch
from torch import nn

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from deepspec.data.online_tap_dataset import (  # noqa: E402
    mask_all_but_last_assistant_turn,
    normalize_record_conversations,
    pack_tap_response,
    unpack_tap_response,
)
from deepspec.data.parser import preprocess_record  # noqa: E402
from deepspec.data.target_cache_dataset import (  # noqa: E402
    AsyncTargetCacheWriter,
    LocalCacheWriteSummary,
    atomic_json_dump,
    build_global_target_cache_shard_map,
    build_target_cache_manifest,
    cleanup_target_cache_tmp_dir,
    finalize_target_cache_index,
    prepare_target_cache_output_dir,
    rename_local_target_cache_shards,
    write_target_cache_manifest,
)


DEFAULT_DSV41_TAP_LAYERS = [36, 37, 38]
DEFAULT_HIDDEN_SIZE = 5120


def reduce_mhc_streams(hidden: torch.Tensor, expected_hidden_size: int = DEFAULT_HIDDEN_SIZE) -> torch.Tensor:
    """
    Collapse DeepSeek-V4.1-Flash's 4 parallel mHC residual streams (`[B, S, 4, H]` or `[S, 4, H]`)
    via arithmetic mean into `[B, S, H]` (or `[S, H]`), while leaving already-reduced `[B, S, H]`
    tensors untouched.
    """
    if hidden.ndim == 4 and hidden.shape[-1] == expected_hidden_size and hidden.shape[-2] == 4:
        return hidden.float().mean(dim=-2).to(torch.bfloat16)
    if hidden.ndim == 3 and hidden.shape[-1] == expected_hidden_size and hidden.shape[-2] == 4:
        return hidden.float().mean(dim=-2).to(torch.bfloat16)
    if hidden.shape[-1] == 4 * expected_hidden_size:
        reshaped = hidden.reshape(*hidden.shape[:-1], 4, expected_hidden_size)
        return reshaped.float().mean(dim=-2).to(torch.bfloat16)
    return hidden.to(torch.bfloat16)


class DeepSeekV41TapExtractor:
    """
    Hooks post-layers `target_layer_ids` (`[36, 37, 38]`) and final norm output on
    `DeepSeek-V4.1-Flash-1214`, forcing full-prefill SWA (`enable_decoder_swa_bounded_replay=False`)
    and CPU Engram table placement (`layers 1, 14`) when loading on an 8x 72GB node.
    """

    def __init__(
        self,
        model: nn.Module,
        *,
        hidden_size: int = DEFAULT_HIDDEN_SIZE,
        default_layer_ids: list[int] | None = None,
    ) -> None:
        self.model = model
        self.hidden_size = int(hidden_size)
        self.default_layer_ids = list(default_layer_ids or DEFAULT_DSV41_TAP_LAYERS)
        self._lock = threading.Lock()
        self._disable_bounded_swa_replay(self.model)

    @staticmethod
    def _disable_bounded_swa_replay(model: nn.Module) -> None:
        cfg = getattr(model, "config", None)
        if cfg is not None:
            setattr(cfg, "enable_decoder_swa_bounded_replay", False)
            setattr(cfg, "decoder_swa_bounded_replay", False)
        for mod in model.modules():
            if hasattr(mod, "enable_decoder_swa_bounded_replay"):
                setattr(mod, "enable_decoder_swa_bounded_replay", False)

    @classmethod
    def from_pretrained(
        cls,
        model_name_or_path: str,
        *,
        cpu_engram_offload: bool = True,
    ) -> "DeepSeekV41TapExtractor":
        from transformers import AutoConfig, AutoModelForCausalLM

        cfg = AutoConfig.from_pretrained(model_name_or_path, trust_remote_code=True)
        setattr(cfg, "enable_decoder_swa_bounded_replay", False)
        if cpu_engram_offload:
            setattr(cfg, "engram_placement", "cpu")

        max_mem: dict[int | str, str] | None = None
        if cpu_engram_offload and torch.cuda.is_available():
            max_mem = {idx: "66GiB" for idx in range(torch.cuda.device_count())}
            max_mem["cpu"] = "384GiB"

        model = AutoModelForCausalLM.from_pretrained(
            model_name_or_path,
            config=cfg,
            dtype=torch.bfloat16,
            device_map="auto" if torch.cuda.is_available() else None,
            max_memory=max_mem,
            trust_remote_code=True,
        ).eval()
        for p in model.parameters():
            p.requires_grad_(False)

        h_size = int(getattr(cfg, "hidden_size", DEFAULT_HIDDEN_SIZE))
        return cls(model, hidden_size=h_size)

    def _locate_decoder_layers(self) -> nn.ModuleList:
        for path in ("model.layers", "language_model.model.layers", "layers"):
            cur: Any = self.model
            ok = True
            for part in path.split("."):
                if not hasattr(cur, part):
                    ok = False
                    break
                cur = getattr(cur, part)
            if ok and isinstance(cur, nn.ModuleList):
                return cur
        raise AttributeError("Could not locate decoder `nn.ModuleList` (`model.layers`) on target model.")

    def _locate_final_norm(self) -> nn.Module | None:
        for path in ("model.norm", "language_model.model.norm", "norm"):
            cur: Any = self.model
            ok = True
            for part in path.split("."):
                if not hasattr(cur, part):
                    ok = False
                    break
                cur = getattr(cur, part)
            if ok and isinstance(cur, nn.Module):
                return cur
        return None

    @torch.no_grad()
    def extract(
        self,
        input_ids: torch.Tensor,
        target_layer_ids: list[int] | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        layer_ids = [int(x) for x in (target_layer_ids or self.default_layer_ids)]
        layers = self._locate_decoder_layers()
        final_norm = self._locate_final_norm()

        captured: dict[int, torch.Tensor] = {}
        final_holder: dict[str, torch.Tensor] = {}
        handles = []

        def _make_layer_hook(l_idx: int):
            def _hook(_mod, _inp, out):
                h = out[0] if isinstance(out, tuple) else out
                captured[l_idx] = reduce_mhc_streams(h.detach(), self.hidden_size).cpu()

            return _hook

        def _norm_hook(_mod, _inp, out):
            h = out[0] if isinstance(out, tuple) else out
            final_holder["last"] = reduce_mhc_streams(h.detach(), self.hidden_size).cpu()

        with self._lock:
            try:
                for lid in layer_ids:
                    handles.append(layers[lid].register_forward_hook(_make_layer_hook(lid)))
                if final_norm is not None:
                    handles.append(final_norm.register_forward_hook(_norm_hook))

                first_dev = next(self.model.parameters()).device
                inp = input_ids.unsqueeze(0) if input_ids.ndim == 1 else input_ids
                out = self.model(
                    input_ids=inp.to(device=first_dev, dtype=torch.long),
                    use_cache=False,
                    output_hidden_states=(final_norm is None),
                )
            finally:
                for h in handles:
                    h.remove()

        ordered = [captured[lid].squeeze(0) for lid in layer_ids]
        target_hidden = torch.cat(ordered, dim=-1).to(torch.bfloat16).contiguous()
        if "last" in final_holder:
            target_last = final_holder["last"].squeeze(0).to(torch.bfloat16).contiguous()
        else:
            raw_last = out.hidden_states[-1]
            target_last = reduce_mhc_streams(raw_last, self.hidden_size).squeeze(0).cpu().contiguous()
        return target_hidden, target_last


def cmd_serve(args: argparse.Namespace) -> None:
    extractor = DeepSeekV41TapExtractor.from_pretrained(
        args.model,
        cpu_engram_offload=not args.no_cpu_engram,
    )
    default_layers = [int(x) for x in args.target_layers.split(",") if x.strip()]

    class TapHandler(BaseHTTPRequestHandler):
        def log_message(self, fmt: str, *log_args: Any) -> None:
            if args.verbose:
                super().log_message(fmt, *log_args)

        def do_GET(self) -> None:  # noqa: N802
            if self.path == "/health":
                body = json.dumps(
                    {
                        "status": "ok",
                        "model": args.model,
                        "hidden_size": extractor.hidden_size,
                        "target_layer_ids": default_layers,
                        "swa_bounded_replay": False,
                    }
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self.send_error(404)

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/extract_taps":
                self.send_error(404)
                return
            length = int(self.headers.get("Content-Length", "0"))
            req = json.loads(self.rfile.read(length).decode("utf-8"))
            inp = torch.tensor(req["input_ids"], dtype=torch.long)
            lids = [int(x) for x in req.get("target_layer_ids", default_layers)]
            th, tl = extractor.extract(inp, target_layer_ids=lids)
            payload = pack_tap_response(
                target_hidden_states=th,
                target_last_hidden_states=tl,
                num_aux_layers=len(lids),
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/octet-stream")
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)

    server = ThreadingHTTPServer((args.host, int(args.port)), TapHandler)
    print(
        f"[tap_server_dsv41] Serving 4-stream mHC residual-mean taps {default_layers} on "
        f"{args.host}:{args.port} (bounded_swa_replay=False)"
    )
    server.serve_forever()


def cmd_build_rolling_cache(args: argparse.Namespace) -> None:
    from transformers import AutoTokenizer

    layer_ids = sorted(int(x) for x in args.target_layers.split(",") if x.strip())
    prepare_target_cache_output_dir(args.output_dir)
    rank_dir = os.path.join(os.path.abspath(args.output_dir), "_tmp", "rank_0")
    os.makedirs(rank_dir, exist_ok=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model, trust_remote_code=True)
    extractor = DeepSeekV41TapExtractor.from_pretrained(
        args.model,
        cpu_engram_offload=not args.no_cpu_engram,
    )

    lines = [
        ln
        for ln in pathlib.Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    sliced = lines[int(args.sample_offset) : int(args.sample_offset) + int(args.max_samples)]

    writer = AsyncTargetCacheWriter(
        rank_dir=rank_dir,
        max_shard_bytes=int(args.max_shard_gib * (1024**3)),
    )
    written = 0
    for idx, raw_line in enumerate(sliced):
        rec = normalize_record_conversations(json.loads(raw_line))
        proc = preprocess_record(
            record=rec,
            tokenizer=tokenizer,
            chat_template=args.chat_template,
            max_length=int(args.max_length),
        )
        input_ids = proc["input_ids"].to(torch.int32)
        attn_mask = proc["attention_mask"].to(torch.uint8)
        loss_mask = proc["loss_mask"].to(torch.uint8)
        if args.train_only_last_turn:
            loss_mask = mask_all_but_last_assistant_turn(loss_mask)
        if int(loss_mask.sum().item()) < int(args.min_loss_tokens) or input_ids.numel() < 16:
            continue

        th, tl = extractor.extract(input_ids, target_layer_ids=layer_ids)
        writer.write_sample(
            input_ids=input_ids,
            attention_mask=attn_mask,
            loss_mask=loss_mask,
            target_hidden_states=th,
            target_last_hidden_states=tl,
        )
        written += 1
        if written % 100 == 0:
            print(f"[rolling-cache] Extracted {written}/{len(sliced)} samples into {args.output_dir}", flush=True)

    writer.close()
    summary = LocalCacheWriteSummary(
        global_rank=0,
        source_sample_start=int(args.sample_offset),
        source_sample_end=int(args.sample_offset) + len(sliced),
        num_local_samples=writer.num_local_samples,
        num_local_shards=len(writer.local_shard_files),
        local_shard_files=writer.local_shard_files,
    ).to_json()
    atomic_json_dump(summary, os.path.join(rank_dir, "summary.json"))

    shard_map, shards = build_global_target_cache_shard_map([summary])
    rename_local_target_cache_shards(
        output_dir=args.output_dir,
        rank_dir=rank_dir,
        summary=summary,
        shard_map=shard_map,
    )
    total_samples = finalize_target_cache_index(
        output_dir=args.output_dir,
        summaries=[summary],
        shard_map=shard_map,
    )
    manifest = build_target_cache_manifest(
        num_samples=total_samples,
        shards=shards,
        target_layer_ids=layer_ids,
        hidden_size=extractor.hidden_size,
        extra_fields={
            "target_model_name_or_path": args.model,
            "sample_offset": int(args.sample_offset),
            "swa_bounded_replay": False,
            "mhc_stream_reduction": "mean_4",
        },
    )
    write_target_cache_manifest(output_dir=args.output_dir, manifest=manifest)
    cleanup_target_cache_tmp_dir(args.output_dir)
    print(f"[OK] Finalized rolling TargetCache shard ({total_samples} samples) at {args.output_dir}")


def cmd_self_test(_: argparse.Namespace) -> None:
    class MockMHCBlock(nn.Module):
        def __init__(self, scale: float) -> None:
            super().__init__()
            self.scale = scale

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            # Emit 4 mHC residual streams `[B, S, 4, H]` with multipliers [1, 2, 3, 4] -> mean = 2.5
            mult = torch.tensor([1.0, 2.0, 3.0, 4.0], device=x.device, dtype=x.dtype).view(1, 1, 4, 1)
            base = x.mean(dim=-2) if x.ndim == 4 else x
            return base.unsqueeze(-2) * mult * self.scale

    class MockCEDModel(nn.Module):
        def __init__(self, hidden_size: int = 32) -> None:
            super().__init__()
            self.config = argparse.Namespace(enable_decoder_swa_bounded_replay=True)
            self.embed = nn.Embedding(128, hidden_size)
            self.layers = nn.ModuleList([MockMHCBlock(1.0) for _ in range(40)])
            self.norm = nn.Identity()

        def forward(self, input_ids: torch.Tensor, **kwargs) -> Any:
            del kwargs
            h = self.embed(input_ids)
            for layer in self.layers:
                h = layer(h)
            h = self.norm(h)
            return argparse.Namespace(hidden_states=(h,))

    mock = MockCEDModel(hidden_size=32).to(torch.bfloat16).eval()
    ext = DeepSeekV41TapExtractor(mock, hidden_size=32, default_layer_ids=[36, 37, 38])
    assert mock.config.enable_decoder_swa_bounded_replay is False

    ids = torch.randint(0, 100, (12,))
    th, tl = ext.extract(ids, target_layer_ids=[36, 37, 38])
    assert th.shape == (12, 3 * 32), f"Unexpected tap shape {th.shape}"
    assert tl.shape == (12, 32), f"Unexpected final tap shape {tl.shape}"

    payload = pack_tap_response(target_hidden_states=th, target_last_hidden_states=tl, num_aux_layers=3)
    th_rt, tl_rt = unpack_tap_response(payload)
    assert torch.equal(th, th_rt) and torch.equal(tl, tl_rt)
    print("[PASS] tap_server_dsv41 4-stream mHC reduction, SWA-replay guard, and DSTAP002 self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_sv = sub.add_parser("serve", help="Run HTTP DSTAP002 tap server for OnlineTapDataset")
    p_sv.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_sv.add_argument("--host", default="0.0.0.0")
    p_sv.add_argument("--port", type=int, default=18200)
    p_sv.add_argument("--target-layers", default="36,37,38")
    p_sv.add_argument("--no-cpu-engram", action="store_true")
    p_sv.add_argument("--verbose", action="store_true")
    p_sv.set_defaults(func=cmd_serve)

    p_rc = sub.add_parser("build-rolling-cache", help="Extract a rolling 20K-sample TargetCache v2 shard")
    p_rc.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_rc.add_argument("--input-jsonl", required=True)
    p_rc.add_argument("--output-dir", required=True)
    p_rc.add_argument("--sample-offset", type=int, default=0)
    p_rc.add_argument("--max-samples", type=int, default=20_000)
    p_rc.add_argument("--max-length", type=int, default=4096)
    p_rc.add_argument("--chat-template", default="deepseek_v41")
    p_rc.add_argument("--target-layers", default="36,37,38")
    p_rc.add_argument("--max-shard-gib", type=float, default=64.0)
    p_rc.add_argument("--min-loss-tokens", type=int, default=8)
    p_rc.add_argument("--train-only-last-turn", action="store_true", default=True)
    p_rc.add_argument("--no-cpu-engram", action="store_true")
    p_rc.set_defaults(func=cmd_build_rolling_cache)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)

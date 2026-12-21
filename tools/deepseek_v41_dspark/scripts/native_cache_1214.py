#!/usr/bin/env python3
"""Build a native DeepSpec 1214 DSpark TargetCache from real SGLang 1214 generations."""

from __future__ import annotations
import argparse, json, math, os, pathlib, subprocess, sys, tempfile

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
MODEL_SPEC = "deepseek-v4.1-flash@no_think"
TARGET_LAYERS = [36, 37, 38]
HIDDEN_SIZE = 5120
CONTEXT_LENGTH = 8192
MAX_NEW_TOKENS = 128
PROMPT_MIN, PROMPT_MAX = 256, 512
HANDSHAKE_DIR = pathlib.Path("/output")
REQUEST_MARKER = HANDSHAKE_DIR / "request.pt"
CURRENT_CAPTURE = HANDSHAKE_DIR / "current.pt"


def _fail(message: str) -> None:
    raise RuntimeError(message)


def _check_model(model: str) -> None:
    if not model or not os.path.isabs(model) or "1214" not in model:
        _fail("model must be an absolute target path containing 1214")


def _validate_request(req: object) -> dict:
    if not isinstance(req, dict):
        _fail("request must be an object")
    rid = req.get("id")
    if isinstance(rid, bool) or not isinstance(rid, (str, int)):
        _fail("invalid request id")
    if req.get("model_spec") != MODEL_SPEC:
        _fail("wrong model_spec profile")
    pt = req.get("prompt_tokens")
    if isinstance(pt, bool) or not isinstance(pt, int):
        _fail("prompt_tokens must be int")
    body = req.get("body")
    if not isinstance(body, dict) or body.get("thinking_enabled") is not False:
        _fail("thinking must be off")
    msgs = body.get("messages")
    if not isinstance(msgs, list) or not msgs:
        _fail("messages must be non-empty")
    roles = []
    for msg in msgs:
        if not isinstance(msg, dict) or not isinstance(msg.get("content"), str):
            _fail("invalid message")
        role = msg.get("role")
        if role not in ("system", "user"):
            _fail("messages must be system/user only")
        roles.append(role)
    if "system" not in roles or "user" not in roles or roles[-1] != "user":
        _fail("messages must be system/user only and end with user")
    t, p = body.get("temperature"), body.get("top_p")
    if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(float(t)) or float(t) < 0:
        _fail("request body must contain a valid temperature")
    if (
        isinstance(p, bool)
        or not isinstance(p, (int, float))
        or not math.isfinite(float(p))
        or not (0 < float(p) <= 1)
    ):
        _fail("request body must contain a valid top_p")
    return {
        "request_id": rid,
        "prompt_tokens": pt,
        "messages": msgs,
        "temperature": float(t),
        "top_p": float(p),
    }


def _select_requests(path: str, count: int) -> list[dict]:
    if count <= 0:
        _fail("--count must be positive")
    candidates = {}
    with open(path, "r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            group = json.loads(line)
            requests = group.get("requests") if isinstance(group, dict) else None
            if not isinstance(requests, list):
                _fail("JSONL row must contain requests list")
            for raw in requests:
                if isinstance(raw, dict):
                    body = raw.get("body")
                    msgs = body.get("messages") if isinstance(body, dict) else None
                    if isinstance(msgs, list) and any(
                        isinstance(msg, dict) and msg.get("role") == "assistant" for msg in msgs
                    ):
                        # Multi-turn records with a previous assistant turn are ineligible for native on-policy cache.
                        continue
                rec = _validate_request(raw)
                if not (PROMPT_MIN <= rec["prompt_tokens"] <= PROMPT_MAX):
                    continue
                rid = rec["request_id"]
                candidates.setdefault((type(rid).__name__, rid), rec)
    if len(candidates) < count:
        _fail(f"need {count} eligible distinct IDs, found {len(candidates)}")
    selected = sorted(candidates.values(), key=lambda r: (type(r["request_id"]).__name__, r["request_id"]))[
        :count
    ]
    if len({(type(r["request_id"]).__name__, r["request_id"]) for r in selected}) != len(selected):
        _fail("selected request IDs must be distinct")
    return selected


def _tokenize_prompts(model: str, selected: list[dict]) -> list[dict]:
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model, trust_remote_code=True)
    rows = []
    for index, rec in enumerate(selected):
        tokens = tokenizer.apply_chat_template(
            rec["messages"],
            enable_thinking=False,
            thinking=False,
            thinking_mode="chat",
            add_generation_prompt=True,
            tokenize=True,
            return_dict=False,
        )
        if hasattr(tokens, "tolist"):
            tokens = tokens.tolist()
        if not isinstance(tokens, list) or not tokens or any(type(x) is not int for x in tokens):
            _fail("apply_chat_template must return non-empty list[int]")
        if len(tokens) > CONTEXT_LENGTH - MAX_NEW_TOKENS:
            _fail("prompt too long")
        rows.append(
            {"index": index, "input_ids": tokens, "temperature": rec["temperature"], "top_p": rec["top_p"]}
        )
    return rows


def _atomic_torch_save(obj: object, path, mode: int = 0o600) -> None:
    import torch

    path = pathlib.Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    try:
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
        with os.fdopen(fd, "wb") as handle:
            torch.save(obj, handle)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()


def _torch_load(path):
    import torch

    return torch.load(path, map_location="cpu", weights_only=True)


def _verify_capture(cap: object, full_ids: list[int]):
    import torch

    if not isinstance(cap, dict) or not {"ids", "th", "tl"}.issubset(cap):
        _fail("capture must be dict with ids/th/tl")
    ids, th, tl = cap["ids"], cap["th"], cap["tl"]
    seq, layers = len(full_ids), len(TARGET_LAYERS)
    if isinstance(ids, torch.Tensor):
        if ids.ndim != 1 or ids.is_floating_point() or ids.dtype == torch.bool:
            _fail("capture ids invalid")
        got = ids.detach().cpu().long().tolist()
    elif isinstance(ids, (list, tuple)):
        got = list(ids)
        if any(type(x) is not int for x in got):
            _fail("capture ids must be ints")
    else:
        _fail("capture ids invalid type")
    if len(got) != seq or got != full_ids:
        _fail("capture ids mismatch")
    if not isinstance(th, torch.Tensor) or not isinstance(tl, torch.Tensor):
        _fail("capture th/tl missing")
    if tuple(th.shape) == (seq, layers, HIDDEN_SIZE):
        th = th.reshape(seq, layers * HIDDEN_SIZE)
    elif tuple(th.shape) == (layers, seq, HIDDEN_SIZE):
        th = th.permute(1, 0, 2).reshape(seq, layers * HIDDEN_SIZE)
    elif tuple(th.shape) != (seq, layers * HIDDEN_SIZE):
        _fail("capture th profile mismatch")
    if tuple(tl.shape) != (seq, HIDDEN_SIZE):
        _fail("capture tl profile mismatch")
    th = th.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    tl = tl.detach().to(device="cpu", dtype=torch.bfloat16).contiguous()
    if not torch.isfinite(th.float()).all() or not torch.isfinite(tl.float()).all():
        _fail("capture non-finite")
    return th, tl


def _verify_intermediate(data: object, prompt_ids: list[int], temperature: float, top_p: float) -> None:
    import torch

    if not isinstance(data, dict) or data.get("verified") is not True:
        _fail("intermediate not verified")
    try:
        same = float(data.get("temperature")) == float(temperature) and float(data.get("top_p")) == float(
            top_p
        )
    except (TypeError, ValueError):
        same = False
    if not same:
        _fail("intermediate sampling profile mismatch")
    ids, mask, attn = data.get("input_ids"), data.get("loss_mask"), data.get("attention_mask")
    th, tl, gen_len = (
        data.get("target_hidden_states"),
        data.get("target_last_hidden_states"),
        data.get("generated_length"),
    )
    if not all(isinstance(x, torch.Tensor) for x in (ids, mask, attn, th, tl)):
        _fail("intermediate tensors missing")
    if isinstance(gen_len, bool) or not isinstance(gen_len, int) or gen_len < 2:
        _fail("bad generated_length")
    if ids.ndim != 1 or ids.is_floating_point() or ids.numel() != len(prompt_ids) + gen_len:
        _fail("input_ids length mismatch")
    if ids.detach().cpu().long()[: len(prompt_ids)].tolist() != list(prompt_ids):
        _fail("prompt mismatch")
    seq = ids.numel()
    expected_mask = torch.zeros(seq, dtype=torch.uint8)
    expected_mask[len(prompt_ids) :] = 1
    ones = torch.ones(seq, dtype=torch.uint8)
    if mask.dtype != torch.uint8 or mask.shape != (seq,) or not torch.equal(mask.cpu(), expected_mask):
        _fail("loss_mask must cover generated suffix")
    if attn.dtype != torch.uint8 or attn.shape != (seq,) or not torch.equal(attn.cpu(), ones):
        _fail("attention_mask invalid")
    if tuple(th.shape) != (seq, len(TARGET_LAYERS) * HIDDEN_SIZE) or tuple(tl.shape) != (seq, HIDDEN_SIZE):
        _fail("intermediate hidden profile mismatch")
    if th.dtype != torch.bfloat16 or tl.dtype != torch.bfloat16:
        _fail("intermediate th/tl must be bf16")
    if not torch.isfinite(th.float()).all() or not torch.isfinite(tl.float()).all():
        _fail("intermediate non-finite")


def _parse_output_ids(result: object) -> list[int]:
    if isinstance(result, list):
        if len(result) != 1:
            _fail("engine.generate returned multiple results")
        result = result[0]
    if not isinstance(result, dict):
        _fail("engine.generate result must be dict")
    ids = result.get("output_ids")
    if ids is None and isinstance(result.get("meta_info"), dict):
        ids = result["meta_info"].get("output_ids")
    if not isinstance(ids, list) or any(type(x) is not int for x in ids):
        _fail("output_ids must be list[int]")
    return ids


def _run_engine(args: argparse.Namespace) -> None:
    _check_model(args.model)
    if not HANDSHAKE_DIR.is_dir():
        _fail("/output handshake directory missing")
    if REQUEST_MARKER.exists():
        _fail("stale partial /output/request.pt marker")
    import sglang_dsv41_sm120_opt

    sglang_dsv41_sm120_opt.bootstrap()
    status = sglang_dsv41_sm120_opt.status()
    if not isinstance(status, dict) or status.get("bootstrapped") is not True:
        _fail("sglang_dsv41_sm120_opt bootstrap failed")
    import sglang

    if getattr(sglang, "__version__", None) != "1.0.0":
        _fail("sglang must be exactly 1.0.0")
    plugin_version = getattr(sglang_dsv41_sm120_opt, "__version__", status.get("version", "unknown"))
    print(
        f"[engine] plugin bootstrap verified (sglang_dsv41_sm120_opt={plugin_version}, "
        f"sglang={sglang.__version__})",
        flush=True,
    )
    import torch
    from sglang import Engine

    count = int(args.count)
    items = [
        json.loads(ln)
        for ln in pathlib.Path(args.inputs).read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    items.sort(key=lambda item: int(item["index"]))
    if len(items) != count or [int(item["index"]) for item in items] != list(range(count)):
        _fail("engine input count/index mismatch")
    items_dir = os.path.join(args.work_dir, "items")
    os.makedirs(items_dir, mode=0o700, exist_ok=True)
    os.chmod(items_dir, 0o700)
    results_path = os.path.join(args.work_dir, "results.jsonl")
    processed, skipped = 0, 0
    engine = Engine(
        model_path=args.model,
        tp_size=8,
        ep_size=8,
        engram_config={"placement": "cpu"},
        disable_cuda_graph=True,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        enable_decoder_swa_bounded_replay=False,
        trust_remote_code=True,
        context_length=CONTEXT_LENGTH,
        mem_fraction_static=0.86,
    )
    try:
        for item in items:
            idx = int(item["index"])
            prompt = item["input_ids"]
            if not isinstance(prompt, list) or not prompt or any(type(x) is not int for x in prompt):
                _fail("engine input_ids invalid")
            temperature, top_p = float(item["temperature"]), float(item["top_p"])
            path = os.path.join(items_dir, f"{idx:05d}.pt")
            if os.path.exists(path):
                data = _torch_load(path)
                _verify_intermediate(data, prompt, temperature, top_p)
                skipped += 1
                processed += 1
                if processed % 8 == 0:
                    print(f"[engine] progress {processed}/{count} rows (skipped={skipped})", flush=True)
                continue
            if REQUEST_MARKER.exists():
                _fail("stale partial /output/request.pt marker")
            generated = _parse_output_ids(
                engine.generate(
                    input_ids=list(prompt),
                    sampling_params={
                        "max_new_tokens": MAX_NEW_TOKENS,
                        "min_new_tokens": 2,
                        "temperature": temperature,
                        "top_p": top_p,
                    },
                )
            )
            if not (2 <= len(generated) <= MAX_NEW_TOKENS):
                _fail("generated token count out of range")
            full_ids = list(prompt) + generated
            if len(full_ids) > CONTEXT_LENGTH:
                _fail("generated sequence exceeds context_length")
            _atomic_torch_save(torch.tensor(full_ids, dtype=torch.long), REQUEST_MARKER)
            marker_created = True
            before = None
            if CURRENT_CAPTURE.exists():
                st = CURRENT_CAPTURE.stat()
                before = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            try:
                engine.generate(
                    input_ids=list(full_ids), sampling_params={"max_new_tokens": 1, "temperature": 0}
                )
            finally:
                if marker_created:
                    try:
                        REQUEST_MARKER.unlink()
                    except FileNotFoundError:
                        pass
            try:
                st = CURRENT_CAPTURE.stat()
            except FileNotFoundError:
                _fail("teacher capture missing (instrumentation hook missing)")
            after = (st.st_ino, st.st_size, st.st_mtime_ns, st.st_ctime_ns)
            if before is not None and after == before:
                _fail("teacher capture stale (hook missing)")
            th, tl = _verify_capture(_torch_load(CURRENT_CAPTURE), full_ids)
            gen_len = len(generated)
            loss_mask = torch.zeros(len(full_ids), dtype=torch.uint8)
            loss_mask[len(prompt) :] = 1
            if int(loss_mask.sum()) != gen_len or gen_len < 2:
                _fail("generated suffix alignment failed")
            data = {
                "index": idx,
                "input_ids": torch.tensor(full_ids, dtype=torch.long),
                "attention_mask": torch.ones(len(full_ids), dtype=torch.uint8),
                "loss_mask": loss_mask,
                "target_hidden_states": th,
                "target_last_hidden_states": tl,
                "generated_length": gen_len,
                "temperature": temperature,
                "top_p": top_p,
                "verified": True,
            }
            _verify_intermediate(data, prompt, temperature, top_p)
            _atomic_torch_save(data, path)
            with open(results_path, "a", encoding="utf-8") as handle:
                handle.write(json.dumps({"index": idx, "generated_length": gen_len, "verified": True}) + "\n")
                handle.flush()
                os.fsync(handle.fileno())
            processed += 1
            if processed % 8 == 0:
                print(f"[engine] progress {processed}/{count} rows (skipped={skipped})", flush=True)
    finally:
        engine.shutdown()
    if processed != count:
        _fail("engine did not process every prompt")
    print(f"[engine] processed={processed} skipped={skipped} verified={processed}", flush=True)


def _write_private_jsonl(path: str, rows: list[dict]) -> None:
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, separators=(",", ":")) + "\n")
        handle.flush()
        os.fsync(handle.fileno())


def _run_parent(args: argparse.Namespace) -> None:
    _check_model(args.model)
    if not args.requests or not args.output_dir:
        _fail("--requests and --output-dir are required")
    if "://" in args.output_dir:
        _fail("--output-dir must be local")
    count = int(args.count)
    inputs = _tokenize_prompts(args.model, _select_requests(args.requests, count))
    if str(REPO_ROOT) not in sys.path:
        sys.path.insert(0, str(REPO_ROOT))
    from deepspec.data.target_cache_dataset import (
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
    import torch

    output_dir = os.path.abspath(args.output_dir)
    prepare_target_cache_output_dir(output_dir)
    work_dir = tempfile.mkdtemp(prefix="native_cache_1214_", dir=os.path.join(output_dir, "_tmp"))
    os.chmod(work_dir, 0o700)
    inputs_path = os.path.join(work_dir, "inputs.jsonl")
    _write_private_jsonl(inputs_path, inputs)
    child_env = os.environ.copy()
    child_env["PYTHONPATH"] = "/plugin"
    child_env["SGLANG_DSV41_SM120_OPT"] = "1"
    child_env["SGLANG_DSV41_SM120_OPT_MODE"] = "stable"
    cmd = [
        sys.executable,
        str(pathlib.Path(__file__).resolve()),
        "--engine",
        "--model",
        args.model,
        "--inputs",
        inputs_path,
        "--work-dir",
        work_dir,
        "--count",
        str(count),
    ]
    proc = subprocess.run(cmd, cwd=str(REPO_ROOT), env=child_env, check=False)
    if proc.returncode != 0:
        _fail(f"engine child failed with exit code {proc.returncode}")
    rank_dir = os.path.join(output_dir, "_tmp", "rank_0")
    os.makedirs(rank_dir, exist_ok=True)
    writer = AsyncTargetCacheWriter(rank_dir=rank_dir, max_shard_bytes=int(args.max_shard_gib * (1024**3)))
    try:
        for index, rec in enumerate(inputs):
            path = os.path.join(work_dir, "items", f"{index:05d}.pt")
            if not os.path.isfile(path):
                _fail(f"missing verified intermediate for row {index}")
            data = _torch_load(path)
            _verify_intermediate(data, rec["input_ids"], rec["temperature"], rec["top_p"])
            full_ids = data["input_ids"].detach().cpu().long()
            gen_len, prompt_len = int(data["generated_length"]), len(rec["input_ids"])
            if full_ids.numel() - gen_len != prompt_len:
                _fail("generated suffix length mismatch")
            if full_ids[:prompt_len].tolist() != rec["input_ids"]:
                _fail("prompt ids mismatch")
            input_ids = full_ids.to(torch.int32).contiguous()
            attention_mask = torch.ones(input_ids.numel(), dtype=torch.uint8)
            loss_mask = torch.zeros(input_ids.numel(), dtype=torch.uint8)
            loss_mask[prompt_len:] = 1
            if int(loss_mask.sum().item()) != gen_len or gen_len < 2:
                _fail("loss_mask suffix invalid")
            th = data["target_hidden_states"].to(dtype=torch.bfloat16).contiguous().cpu()
            tl = data["target_last_hidden_states"].to(dtype=torch.bfloat16).contiguous().cpu()
            writer.write_sample(
                input_ids=input_ids,
                attention_mask=attention_mask,
                loss_mask=loss_mask,
                target_hidden_states=th,
                target_last_hidden_states=tl,
            )
    finally:
        writer.close()
    if writer.num_local_samples != count:
        _fail("native cache writer dropped rows")
    summary = LocalCacheWriteSummary(
        global_rank=0,
        source_sample_start=0,
        source_sample_end=count,
        num_local_samples=writer.num_local_samples,
        num_local_shards=len(writer.local_shard_files),
        local_shard_files=writer.local_shard_files,
    ).to_json()
    atomic_json_dump(summary, os.path.join(rank_dir, "summary.json"))
    shard_map, shards = build_global_target_cache_shard_map([summary])
    rename_local_target_cache_shards(
        output_dir=output_dir, rank_dir=rank_dir, summary=summary, shard_map=shard_map
    )
    total_samples = finalize_target_cache_index(
        output_dir=output_dir, summaries=[summary], shard_map=shard_map
    )
    if total_samples != count:
        _fail("final target cache row count mismatch")
    manifest = build_target_cache_manifest(
        num_samples=total_samples,
        shards=shards,
        target_layer_ids=TARGET_LAYERS,
        hidden_size=HIDDEN_SIZE,
        extra_fields={
            "target_model_name_or_path": args.model,
            "swa_bounded_replay": False,
            "mhc_stream_reduction": "mean_4",
            "thinking_mode": "chat",
        },
    )
    write_target_cache_manifest(output_dir=output_dir, manifest=manifest)
    cleanup_target_cache_tmp_dir(output_dir)
    print(
        f"[OK] native TargetCache rows={total_samples} shards={len(shards)} hidden={HIDDEN_SIZE}", flush=True
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--requests")
    parser.add_argument("--count", type=int, default=160)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output-dir")
    parser.add_argument("--engine", action="store_true")
    parser.add_argument("--inputs")
    parser.add_argument("--work-dir")
    parser.add_argument("--max-shard-gib", type=float, default=64.0)
    args = parser.parse_args()
    if args.engine:
        if not args.inputs or not args.work_dir:
            _fail("--inputs and --work-dir required with --engine")
        _run_engine(args)
    else:
        _run_parent(args)


if __name__ == "__main__":
    main()

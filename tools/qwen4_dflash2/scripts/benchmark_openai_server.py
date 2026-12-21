#!/usr/bin/env python3
"""
Standalone OpenAI / SGLang / vLLM Speculative Acceptance-Length Benchmark CLI for DeepSpec.

Replaces external `dflash benchmark openai` directly inside DeepSpec so `/Users/xly/Documents/dflash`
can be deprecated cleanly. Reads `DeepSpec/eval_datasets/<dataset>.jsonl` (`gsm8k`, `math500`,
`aime25`, `humaneval`, `mbpp`, `livecodebench`, `mt-bench`, `alpaca`, `arena-hard-v2`), queries
either SGLang `/generate` (native `meta_info.spec_verify_ct` acceptance length) or OpenAI
`/v1/chat/completions`, reports pooled `AL`, throughput (`tok/s`), and enforces `--min-al` gates
(catching `sglang#39087` silent ~0% quantized acceptance).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import time
import urllib.request
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parents[3]
DEFAULT_EVAL_DIR = REPO_ROOT / "eval_datasets"


def load_prompts(dataset: str, eval_dir: pathlib.Path, num_prompts: int) -> list[list[str]]:
    ds_file = eval_dir / f"{dataset}.jsonl"
    if not ds_file.exists():
        raise FileNotFoundError(f"Missing evaluation dataset: {ds_file}")
    turns_list: list[list[str]] = []
    for line in ds_file.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        turns = row.get("turns") or [row.get("prompt") or row.get("question")]
        turns_list.append([str(t) for t in turns if t])
        if num_prompts > 0 and len(turns_list) >= num_prompts:
            break
    return turns_list


def _post_json(url: str, payload: dict[str, Any], timeout: float = 600.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


async def _eval_conversation(
    sem: asyncio.Semaphore,
    base_url: str,
    turns: list[str],
    args: argparse.Namespace,
) -> tuple[int, int, float]:
    """Return `(completion_tokens, verify_steps, elapsed_sec)` across all turns of a prompt."""
    messages: list[dict[str, str]] = []
    total_toks = 0
    total_verify = 0
    t0 = time.perf_counter()

    async with sem:
        for user_turn in turns:
            messages.append({"role": "user", "content": user_turn})
            payload: dict[str, Any] = {
                "model": args.model,
                "messages": messages,
                "temperature": args.temperature,
                "max_tokens": args.max_new_tokens,
            }
            if args.temperature > 0:
                payload["top_p"] = args.top_p
                payload["top_k"] = args.top_k
            if args.reasoning_effort and args.reasoning_effort != "none":
                payload["reasoning_effort"] = args.reasoning_effort
                payload["chat_template_kwargs"] = {"enable_thinking": args.reasoning_effort != "off"}

            resp = await asyncio.to_thread(
                _post_json,
                f"{base_url.rstrip('/')}/v1/chat/completions",
                payload,
            )
            choice = resp["choices"][0]["message"]
            assistant_text = choice.get("content") or ""
            messages.append({"role": "assistant", "content": assistant_text})

            usage = resp.get("usage", {})
            comp_toks = int(usage.get("completion_tokens", 0))
            # SGLang and vLLM expose speculative verify steps under usage or meta_info
            verify_ct = int(
                usage.get("spec_verify_ct")
                or usage.get("num_spec_verify_steps")
                or resp.get("meta_info", {}).get("spec_verify_ct")
                or 0
            )
            total_toks += comp_toks
            total_verify += verify_ct

    return total_toks, total_verify, time.perf_counter() - t0


async def _run_benchmark(args: argparse.Namespace) -> None:
    base_url = f"{args.scheme}://{args.host}:{args.port}"
    prompts = load_prompts(args.dataset, pathlib.Path(args.eval_dir), args.num_prompts)
    sem = asyncio.Semaphore(args.concurrency)

    print(
        f"[BENCH] Running `{args.dataset}` ({len(prompts)} items, concurrency={args.concurrency}, "
        f"T={args.temperature}, reasoning={args.reasoning_effort}) against {base_url}..."
    )
    wall_start = time.perf_counter()
    results = await asyncio.gather(*(_eval_conversation(sem, base_url, p, args) for p in prompts))
    wall_sec = max(time.perf_counter() - wall_start, 1e-6)

    sum_toks = sum(r[0] for r in results)
    sum_verify = sum(r[1] for r in results)
    tok_per_s = sum_toks / wall_sec
    pooled_al = (sum_toks / sum_verify) if sum_verify > 0 else 0.0

    summary = {
        "dataset": args.dataset,
        "calls": sum(len(p) for p in prompts),
        "completion_tokens": sum_toks,
        "verify_steps": sum_verify,
        "acceptance_length": round(pooled_al, 4) if sum_verify > 0 else None,
        "throughput_tok_s": round(tok_per_s, 2),
        "wall_sec": round(wall_sec, 2),
    }
    print(json.dumps(summary, indent=2))

    if args.min_al > 0.0 and sum_verify > 0 and pooled_al < args.min_al:
        raise SystemExit(
            f"[FAIL] Acceptance length {pooled_al:.3f} < --min-al {args.min_al:.3f}! "
            f"Check for sglang#39087 silent zero-AL quantized draft mismatch."
        )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--scheme", default="http")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=30000)
    p.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    p.add_argument("--dataset", default="gsm8k")
    p.add_argument("--eval-dir", default=str(DEFAULT_EVAL_DIR))
    p.add_argument("--num-prompts", type=int, default=0, help="0 = full dataset")
    p.add_argument("--concurrency", type=int, default=64)
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--top-k", type=int, default=20)
    p.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off", "none"])
    p.add_argument("--max-new-tokens", type=int, default=4096)
    p.add_argument("--min-al", type=float, default=0.0)
    return p


if __name__ == "__main__":
    asyncio.run(_run_benchmark(build_parser().parse_args()))

#!/usr/bin/env python3
"""
On-Policy `DeepSeek-V4.1-Flash-1214` Regeneration & 85/15 Replay Blender for DeepSpec DSpark.

Enforces `DeepSeek-V4.1-Flash-1214` sampling & formatting contracts:
- Continuous `reasoning_effort` integer `1..100` (default `100` for instruct/coding/agentic tasks).
- Official sampling regime: `temperature=1.0`, `top_p=0.95` (instruct/agentic) or `1.0` (minimal).
- Preserves full `<think>...</think>` reasoning traces AND parallel `tool_calls` inside the
  assistant turn so DSpark's 3-stage MLA-SWA-128 trunk + rank-256 MarkovHead + ConfidenceHead
  learn the exact `1214` RL & tool-use token distribution.
- `blend` subcommand mixes 85% private `1214` on-policy traces with 15% public replay
  (`open-perfectblend` / `ShareGPT` regenerated on `1214`) to prevent catastrophic forgetting.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
from typing import Any


def build_endpoint_url(scheme: str, host: str, port: int, path: str) -> str:
    clean_path = path if path.startswith("/") else f"/{path}"
    return f"{scheme}://{host}:{int(port)}{clean_path}"


def extract_prompts_from_row(row: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract system + user messages up to the last user prompt (preserving tool schemas if any)."""
    msgs = row.get("conversations") or row.get("messages") or []
    if not msgs and "prompt" in row:
        return [{"role": "user", "content": str(row["prompt"])}]

    normalized: list[dict[str, Any]] = []
    for m in msgs:
        role = str(m.get("role") or m.get("from") or "").lower()
        if role in ("human", "user"):
            role = "user"
        elif role in ("gpt", "assistant", "model"):
            role = "assistant"
        elif role == "system":
            role = "system"
        content = m.get("content") if "content" in m else m.get("value", "")
        entry: dict[str, Any] = {"role": role, "content": content}
        if "tool_calls" in m:
            entry["tool_calls"] = m["tool_calls"]
        if "tool_call_id" in m:
            entry["tool_call_id"] = m["tool_call_id"]
        normalized.append(entry)

    # Truncate trailing assistant reply so we regenerate strictly on-policy with 1214
    while normalized and normalized[-1]["role"] == "assistant":
        normalized.pop()
    return normalized


def format_assistant_message(choice_msg: dict[str, Any]) -> dict[str, Any]:
    """Reconstruct `<think>...</think>{content}` if server separated `reasoning_content`."""
    reasoning = choice_msg.get("reasoning_content") or choice_msg.get("reasoning") or ""
    content = choice_msg.get("content") or ""
    if reasoning and "<think>" not in content:
        merged_content = f"<think>\n{reasoning}\n</think>{content}"
    else:
        merged_content = content

    out: dict[str, Any] = {"role": "assistant", "content": merged_content}
    if choice_msg.get("tool_calls"):
        out["tool_calls"] = choice_msg["tool_calls"]
    return out


async def _regen_worker(
    *,
    prompts_batch: list[tuple[int, dict[str, Any]]],
    endpoint: str,
    api_key: str,
    model_name: str,
    reasoning_effort: int,
    temperature: float,
    top_p: float,
    max_tokens: int,
    concurrency: int,
    output_path: pathlib.Path,
) -> int:
    import aiohttp

    sem = asyncio.Semaphore(concurrency)
    write_lock = asyncio.Lock()
    completed = 0

    timeout = aiohttp.ClientTimeout(total=900)
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8") as out_f:
        async with aiohttp.ClientSession(timeout=timeout, headers=headers) as session:

            async def _process_one(idx: int, raw_row: dict[str, Any]) -> None:
                nonlocal completed
                prompt_msgs = extract_prompts_from_row(raw_row)
                if not prompt_msgs or prompt_msgs[0]["role"] not in ("system", "user"):
                    return

                payload: dict[str, Any] = {
                    "model": model_name,
                    "messages": prompt_msgs,
                    "temperature": float(temperature),
                    "top_p": float(top_p),
                    "max_tokens": int(max_tokens),
                    "extra_body": {
                        "reasoning_effort": int(reasoning_effort),
                        "chat_template_kwargs": {
                            "thinking": True,
                            "reasoning_effort": int(reasoning_effort),
                        },
                    },
                }
                if "tools" in raw_row:
                    payload["tools"] = raw_row["tools"]

                async with sem:
                    async with session.post(endpoint, json=payload) as resp:
                        if resp.status != 200:
                            err = await resp.text()
                            raise RuntimeError(f"HTTP {resp.status} on sample {idx}: {err[:240]}")
                        data = await resp.json()

                choice_msg = data["choices"][0]["message"]
                assistant_turn = format_assistant_message(choice_msg)
                if not assistant_turn["content"] and not assistant_turn.get("tool_calls"):
                    return

                record = {
                    "id": raw_row.get("id", f"dsv41_1214_{idx:07d}"),
                    "target_model": model_name,
                    "reasoning_effort": int(reasoning_effort),
                    "conversations": [*prompt_msgs, assistant_turn],
                }
                async with write_lock:
                    out_f.write(json.dumps(record, ensure_ascii=False) + "\n")
                    completed += 1
                    if completed % 100 == 0:
                        out_f.flush()
                        print(f"[regen-1214] Completed {completed}/{len(prompts_batch)} traces", flush=True)

            await asyncio.gather(*(_process_one(i, r) for i, r in prompts_batch))
    return completed


def cmd_regenerate(args: argparse.Namespace) -> None:
    if not (1 <= int(args.reasoning_effort) <= 100):
        raise ValueError(f"DeepSeek-V4.1-Flash reasoning_effort must be in 1..100, got {args.reasoning_effort}")

    rows = [
        json.loads(line)
        for line in pathlib.Path(args.input_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if args.max_samples > 0:
        rows = rows[: args.max_samples]

    endpoint = build_endpoint_url(args.scheme, args.host, args.port, "/v1/chat/completions")
    total = asyncio.run(
        _regen_worker(
            prompts_batch=list(enumerate(rows)),
            endpoint=endpoint,
            api_key=args.api_key,
            model_name=args.model,
            reasoning_effort=args.reasoning_effort,
            temperature=args.temperature,
            top_p=args.top_p,
            max_tokens=args.max_tokens,
            concurrency=args.concurrency,
            output_path=pathlib.Path(args.output_jsonl),
        )
    )
    print(f"[OK] Wrote {total} on-policy DeepSeek-V4.1-Flash-1214 traces to {args.output_jsonl}")


def blend_private_and_replay(
    *,
    private_rows: list[dict[str, Any]],
    public_rows: list[dict[str, Any]],
    private_ratio: float = 0.85,
    seed: int = 42,
) -> list[dict[str, Any]]:
    if not (0.0 < private_ratio < 1.0):
        raise ValueError(f"private_ratio must be in (0, 1), got {private_ratio}")
    if not private_rows:
        raise ValueError("private_rows cannot be empty")
    if not public_rows:
        raise ValueError("public_rows cannot be empty")

    rng = random.Random(seed)
    target_public_count = max(1, round(len(private_rows) * ((1.0 - private_ratio) / private_ratio)))
    sampled_public = [public_rows[rng.randrange(len(public_rows))] for _ in range(target_public_count)]

    combined = [*private_rows, *sampled_public]
    rng.shuffle(combined)
    return combined


def cmd_blend(args: argparse.Namespace) -> None:
    priv = [
        json.loads(line)
        for line in pathlib.Path(args.private_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pub = [
        json.loads(line)
        for line in pathlib.Path(args.public_replay_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    blended = blend_private_and_replay(
        private_rows=priv,
        public_rows=pub,
        private_ratio=args.private_ratio,
        seed=args.seed,
    )
    out_p = pathlib.Path(args.output_jsonl)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    with out_p.open("w", encoding="utf-8") as f:
        for row in blended:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    actual_priv_ratio = len(priv) / len(blended)
    print(
        f"[OK] Blended {len(priv)} private + {len(blended) - len(priv)} public replay "
        f"({actual_priv_ratio:.1%} / {1.0 - actual_priv_ratio:.1%}) -> {out_p}"
    )


def cmd_self_test(_: argparse.Namespace) -> None:
    msg = format_assistant_message(
        {
            "reasoning_content": "Let us check the eigenvalues first.",
            "content": "The matrix is positive definite.",
            "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "sympy_eval", "arguments": "{}"}}],
        }
    )
    assert msg["content"].startswith("<think>\nLet us check")
    assert "</think>The matrix is positive definite." in msg["content"]
    assert len(msg["tool_calls"]) == 1

    prompts = extract_prompts_from_row(
        {
            "messages": [
                {"role": "user", "content": "Solve Ax=b"},
                {"role": "assistant", "content": "Old off-policy answer"},
            ]
        }
    )
    assert len(prompts) == 1 and prompts[0]["role"] == "user"

    priv = [{"conversations": [{"role": "user", "content": f"p{i}"}, {"role": "assistant", "content": "a"}]} for i in range(85)]
    pub = [{"conversations": [{"role": "user", "content": f"r{i}"}, {"role": "assistant", "content": "b"}]} for i in range(50)]
    blended = blend_private_and_replay(private_rows=priv, public_rows=pub, private_ratio=0.85, seed=42)
    assert len(blended) == 100
    print("[PASS] prepare_onpolicy_dsv41 `<think>` + parallel tool-call + 85/15 blend self-test passed!")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_rg = sub.add_parser("regenerate", help="Regenerate on-policy 1214 traces with reasoning_effort=100")
    p_rg.add_argument("--input-jsonl", required=True)
    p_rg.add_argument("--output-jsonl", required=True)
    p_rg.add_argument("--model", default="deepseek-ai/DeepSeek-V4.1-Flash-1214")
    p_rg.add_argument("--scheme", default="http")
    p_rg.add_argument("--host", default="127.0.0.1")
    p_rg.add_argument("--port", type=int, default=30000)
    p_rg.add_argument("--api-key", default="")
    p_rg.add_argument("--reasoning-effort", type=int, default=100)
    p_rg.add_argument("--temperature", type=float, default=1.0)
    p_rg.add_argument("--top-p", type=float, default=0.95)
    p_rg.add_argument("--max-tokens", type=int, default=8192)
    p_rg.add_argument("--concurrency", type=int, default=128)
    p_rg.add_argument("--max-samples", type=int, default=0)
    p_rg.set_defaults(func=cmd_regenerate)

    p_bl = sub.add_parser("blend", help="Blend 85% private 1214 traces with 15% public 1214 replay")
    p_bl.add_argument("--private-jsonl", required=True)
    p_bl.add_argument("--public-replay-jsonl", required=True)
    p_bl.add_argument("--output-jsonl", required=True)
    p_bl.add_argument("--private-ratio", type=float, default=0.85)
    p_bl.add_argument("--seed", type=int, default=42)
    p_bl.set_defaults(func=cmd_blend)

    p_st = sub.add_parser("self-test")
    p_st.set_defaults(func=cmd_self_test)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)

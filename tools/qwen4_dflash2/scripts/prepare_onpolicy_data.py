#!/usr/bin/env python3
"""
On-Policy Thinking-Trace Regeneration & Replay-Blending Pipeline for DeepSpec DFlash2.

Emits JSONL rows containing both `conversations` (native DeepSpec `JsonLineDataset` /
`OnlineTapDataset` / `prepare_target_cache.py` schema) and `messages` (SpecForge /
OpenAI compatibility), preserving `<think>...</think>` reasoning traces on the target
assistant turn while stripping historical hidden reasoning turns.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import pathlib
import random
import re
from typing import Any

THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", flags=re.DOTALL)


def strip_hidden_thinking(text: str) -> str:
    return THINK_BLOCK_RE.sub("", text).strip()


def normalize_messages(raw_item: dict[str, Any]) -> list[dict[str, str]]:
    if "conversations" in raw_item and isinstance(raw_item["conversations"], list):
        role_map = {"human": "user", "gpt": "assistant", "system": "system", "user": "user", "assistant": "assistant"}
        msgs = [
            {
                "role": role_map.get(m.get("from", m.get("role", "")), "user"),
                "content": m.get("value", m.get("content", "")),
            }
            for m in raw_item["conversations"]
        ]
    elif "messages" in raw_item and isinstance(raw_item["messages"], list):
        msgs = raw_item["messages"]
    elif "instruction" in raw_item or "prompt" in raw_item or "question" in raw_item:
        user_text = raw_item.get("instruction") or raw_item.get("prompt") or raw_item.get("question") or ""
        if raw_item.get("input"):
            user_text = f"{user_text}\n\n{raw_item['input']}"
        msgs = [{"role": "user", "content": str(user_text)}]
    else:
        return []

    cleaned: list[dict[str, str]] = []
    for m in msgs:
        role = str(m.get("role", "")).strip()
        content = str(m.get("content", "")).strip()
        if not content or role not in ("system", "user", "assistant"):
            continue
        if role == "assistant":
            content = strip_hidden_thinking(content)
        cleaned.append({"role": role, "content": content})

    while cleaned and cleaned[-1]["role"] == "assistant":
        cleaned.pop()

    if not any(m["role"] == "user" for m in cleaned):
        return []
    return cleaned


def cmd_build_public_prompts(args: argparse.Namespace) -> None:
    from datasets import load_dataset

    rng = random.Random(args.seed)
    total = int(args.total_prompts)
    quotas = {
        "nemotron": int(total * 0.45),
        "code": int(total * 0.25),
        "math": int(total * 0.15),
        "chat": total - int(total * 0.45) - int(total * 0.25) - int(total * 0.15),
    }
    sources: list[tuple[str, str, str | None, str, int]] = [
        ("nemotron", "nvidia/Nemotron-Post-Training-Dataset-v2", None, "chat", quotas["nemotron"]),
        ("code_alpaca", "sahil2801/CodeAlpaca-20k", None, "train", quotas["code"] // 2),
        ("opencode", "nvidia/OpenCodeInstruct", None, "train", quotas["code"] - quotas["code"] // 2),
        ("gsm8k", "openai/gsm8k", "main", "train", min(7473, quotas["math"] // 2)),
        ("ultrachat", "HuggingFaceH4/ultrachat_200k", None, "train_sft", quotas["chat"]),
    ]

    collected: list[dict[str, Any]] = []
    for tag, repo, subset, split, target_n in sources:
        if target_n <= 0:
            continue
        print(f"[LOAD] Streaming up to {target_n:,} prompts from {repo} (split={split})...")
        try:
            ds = load_dataset(repo, subset, split=split, streaming=True)
        except Exception as exc:
            print(f"[WARN] Could not stream {repo} ({exc}); skipping `{tag}`.")
            continue
        count = 0
        for row in ds:
            msgs = normalize_messages(row)
            if not msgs:
                continue
            collected.append({"source": tag, "conversations": msgs, "messages": msgs})
            count += 1
            if count >= target_n:
                break
        print(f"       Collected {count:,} prompts for `{tag}`.")

    rng.shuffle(collected)
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for idx, item in enumerate(collected):
            item["id"] = f"pub_{idx:07d}"
            f.write(json.dumps(item, ensure_ascii=False) + "\n")
    print(f"[OK] Wrote {len(collected):,} public prompts to {out_path}")


async def _regen_worker(
    sem: asyncio.Semaphore,
    client: Any,
    item: dict[str, Any],
    args: argparse.Namespace,
) -> dict[str, Any] | None:
    msgs = normalize_messages(item)
    if not msgs:
        return None
    extra_body: dict[str, Any] = {"top_k": args.top_k}
    if args.reasoning_effort and args.reasoning_effort != "none":
        extra_body["chat_template_kwargs"] = {"enable_thinking": args.reasoning_effort != "off"}
        extra_body["reasoning_effort"] = args.reasoning_effort

    async with sem:
        for attempt in range(3):
            try:
                resp = await client.chat.completions.create(
                    model=args.model,
                    messages=msgs,
                    temperature=args.temperature,
                    top_p=args.top_p,
                    max_tokens=args.max_new_tokens,
                    extra_body=extra_body,
                )
                choice = resp.choices[0].message
                visible = (choice.content or "").strip()
                reasoning = getattr(choice, "reasoning_content", None) or getattr(choice, "reasoning", None)
                full_assistant = f"<think>\n{str(reasoning).strip()}\n</think>\n{visible}" if reasoning else visible
                if not full_assistant:
                    return None
                out_conv = [*msgs, {"role": "assistant", "content": full_assistant}]
                return {
                    "id": item.get("id", ""),
                    "source": item.get("source", "onpolicy"),
                    "conversations": out_conv,
                    "messages": out_conv,
                    "reasoning_effort": args.reasoning_effort,
                }
            except Exception as exc:
                if attempt == 2:
                    print(f"[WARN] Failed {item.get('id', '?')}: {exc}")
                    return None
                await asyncio.sleep(1.5 * (attempt + 1))
    return None


async def _run_regen(args: argparse.Namespace) -> None:
    from openai import AsyncOpenAI

    in_path = pathlib.Path(args.input)
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    done_ids: set[str] = set()
    if out_path.exists() and args.resume:
        for line in out_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(json.loads(line).get("id", ""))

    items: list[dict[str, Any]] = []
    with in_path.open("r", encoding="utf-8") as f:
        for idx, line in enumerate(f):
            if not line.strip():
                continue
            row = json.loads(line)
            row.setdefault("id", f"row_{idx:07d}")
            if row["id"] not in done_ids:
                items.append(row)
            if args.max_samples and len(items) >= args.max_samples:
                break

    base_url = f"{args.scheme}://{args.host}:{args.port}/v1"
    client = AsyncOpenAI(base_url=base_url, api_key=args.api_key, timeout=600.0)
    sem = asyncio.Semaphore(args.concurrency)

    mode = "a" if (out_path.exists() and args.resume) else "w"
    written = 0
    batch_size = max(args.concurrency * 4, 64)
    with out_path.open(mode, encoding="utf-8") as out_f:
        for start in range(0, len(items), batch_size):
            chunk = items[start : start + batch_size]
            results = await asyncio.gather(*(_regen_worker(sem, client, it, args) for it in chunk))
            for res in results:
                if res is not None:
                    out_f.write(json.dumps(res, ensure_ascii=False) + "\n")
                    written += 1
            out_f.flush()
            print(f"        Progress: {min(start + batch_size, len(items)):,}/{len(items):,} (saved={written:,})")
    print(f"[OK] Saved {written:,} DeepSpec on-policy conversations to {out_path}")


def cmd_regen_onpolicy(args: argparse.Namespace) -> None:
    asyncio.run(_run_regen(args))


def cmd_blend_private(args: argparse.Namespace) -> None:
    rng = random.Random(args.seed)
    priv_rows = [
        json.loads(line)
        for line in pathlib.Path(args.private_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    pub_rows = [
        json.loads(line)
        for line in pathlib.Path(args.public_replay_jsonl).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if not (0.0 <= args.replay_ratio < 1.0):
        raise ValueError("--replay-ratio must be in [0.0, 1.0)")

    target_replay_n = int(round(len(priv_rows) * args.replay_ratio / max(1.0 - args.replay_ratio, 1e-6)))
    replay_slice = (
        rng.sample(pub_rows, target_replay_n)
        if len(pub_rows) >= target_replay_n
        else [rng.choice(pub_rows) for _ in range(target_replay_n)]
    )

    combined = [*priv_rows, *replay_slice]
    rng.shuffle(combined)
    out_path = pathlib.Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as f:
        for row in combined:
            if "conversations" not in row and "messages" in row:
                row["conversations"] = row["messages"]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    print(
        f"[OK] Blended DeepSpec dataset written to {out_path} "
        f"(private={len(priv_rows):,}, replay={len(replay_slice):,}, total={len(combined):,})"
    )


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    p_pub = sub.add_parser("build-public-prompts")
    p_pub.add_argument("--total-prompts", type=int, default=100_000)
    p_pub.add_argument("--seed", type=int, default=42)
    p_pub.add_argument("--output", required=True)
    p_pub.set_defaults(func=cmd_build_public_prompts)

    p_reg = sub.add_parser("regen-onpolicy")
    p_reg.add_argument("--input", required=True)
    p_reg.add_argument("--output", required=True)
    p_reg.add_argument("--scheme", default="http")
    p_reg.add_argument("--host", default="127.0.0.1")
    p_reg.add_argument("--port", type=int, default=8000)
    p_reg.add_argument("--api-key", default="EMPTY")
    p_reg.add_argument("--model", default="RadixArk/Qwen4-35B-A3B-NVFP4")
    p_reg.add_argument("--reasoning-effort", default="high", choices=["xhigh", "high", "low", "off", "none"])
    p_reg.add_argument("--temperature", type=float, default=1.0)
    p_reg.add_argument("--top-p", type=float, default=0.95)
    p_reg.add_argument("--top-k", type=int, default=20)
    p_reg.add_argument("--max-new-tokens", type=int, default=6144)
    p_reg.add_argument("--concurrency", type=int, default=64)
    p_reg.add_argument("--max-samples", type=int, default=0)
    p_reg.add_argument("--resume", action="store_true")
    p_reg.set_defaults(func=cmd_regen_onpolicy)

    p_bld = sub.add_parser("blend-private")
    p_bld.add_argument("--private-jsonl", required=True)
    p_bld.add_argument("--public-replay-jsonl", required=True)
    p_bld.add_argument("--replay-ratio", type=float, default=0.15)
    p_bld.add_argument("--seed", type=int, default=42)
    p_bld.add_argument("--output", required=True)
    p_bld.set_defaults(func=cmd_blend_private)
    return p


if __name__ == "__main__":
    cli = build_parser().parse_args()
    cli.func(cli)

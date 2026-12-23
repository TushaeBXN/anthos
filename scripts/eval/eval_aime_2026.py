#!/usr/bin/env python3
"""Official MathArena/aime_2026 (30 competition math problems) evaluator for local Ollama models."""
from __future__ import annotations

import argparse
import json
import re
import time
import urllib.request
from pathlib import Path

OLLAMA_HOST = "http://localhost:11434"
OUT_DIR = Path("/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/scripts/eval/results")


def load_aime_2026() -> list[dict]:
    from datasets import load_dataset
    ds = load_dataset("MathArena/aime_2026", split="train")
    rows = []
    for i, r in enumerate(ds):
        prob = r.get("problem") or r.get("question") or r.get("Problem") or ""
        ans = r.get("answer") if "answer" in r else r.get("Answer")
        rows.append({"idx": i + 1, "problem": str(prob).strip(), "answer": int(str(ans).strip())})
    return rows


def extract_aime_int(text: str) -> int | None:
    # 1. Prefer \boxed{N}
    boxed = re.findall(r"\\boxed\{([^{}]+)\}", text)
    if boxed:
        nums = re.findall(r"\b(\d{1,3})\b", boxed[-1])
        if nums:
            return int(nums[-1])
    # 2. Fallback: explicit "answer is N"
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*{0,2}(\d{1,3})\b", text, re.IGNORECASE)
    if m:
        return int(m[-1])
    # 3. Last 0-999 integer in the response
    nums = re.findall(r"\b(\d{1,3})\b", text)
    return int(nums[-1]) if nums else None


def query_ollama(model: str, problem: str, max_tokens: int = 2048) -> tuple[str, float, dict]:
    prompt = (
        "Solve the following AIME 2026 competition math problem step by step. "
        "The final answer is an integer from 0 to 999. "
        "Put your final integer answer inside \\boxed{}.\n\n"
        f"{problem}"
    )
    payload = json.dumps({
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "think": False,
        "stream": False,
        "options": {"temperature": 0.0, "num_predict": max_tokens},
    }).encode("utf-8")
    req = urllib.request.Request(
        f"{OLLAMA_HOST}/api/chat",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    t0 = time.monotonic()
    with urllib.request.urlopen(req, timeout=240) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    elapsed = time.monotonic() - t0
    msg = data.get("message") or {}
    return str(msg.get("content") or ""), elapsed, {
        "prompt_tokens": data.get("prompt_eval_count"),
        "completion_tokens": data.get("eval_count"),
        "done_reason": data.get("done_reason"),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--max-tokens", type=int, default=2048)
    args = ap.parse_args()

    rows = load_aime_2026()
    print(f"=== MathArena/aime_2026 ({len(rows)} problems) | Model: {args.model} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    out_file = OUT_DIR / f"aime2026_{safe_name}.jsonl"

    correct = 0
    total_sec = 0.0
    results = []
    for r in rows:
        reply, sec, meta = query_ollama(args.model, r["problem"], max_tokens=args.max_tokens)
        total_sec += sec
        pred = extract_aime_int(reply)
        ok = (pred == r["answer"])
        if ok:
            correct += 1
        rec = {
            "model": args.model,
            "idx": r["idx"],
            "expected": r["answer"],
            "predicted": pred,
            "correct": ok,
            "elapsed_sec": round(sec, 2),
            **meta,
        }
        results.append(rec)
        print(f"  [{r['idx']:2d}/{len(rows)}] {'PASS' if ok else 'FAIL'} | exp={r['answer']:3d} pred={str(pred):>4s} | {sec:5.1f}s | done={meta.get('done_reason')}", flush=True)

    with out_file.open("w", encoding="utf-8") as fh:
        for rec in results:
            fh.write(json.dumps(rec) + "\n")

    print(f"\nSUMMARY ({args.model}): {correct}/{len(rows)} ({100.0 * correct / len(rows):.1f}%) | avg {total_sec / len(rows):.1f}s/prob | saved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()

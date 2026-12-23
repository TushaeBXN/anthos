#!/usr/bin/env python3
"""Official GPQA Diamond (graduate-level STEM multiple choice) evaluator for local Ollama models."""
from __future__ import annotations

import argparse
import json
import random
import re
import time
import urllib.request
from pathlib import Path

OLLAMA_HOST = "http://localhost:11434"
OUT_DIR = Path("/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/scripts/eval/results")


def load_gpqa_diamond(n: int = 50, seed: int = 42) -> list[dict]:
    from datasets import load_dataset
    rng = random.Random(seed)
    rows = []
    try:
        ds = load_dataset("Idavidrein/gpqa", "gpqa_diamond", split="train")
        items = list(ds)
        rng.shuffle(items)
        for i, r in enumerate(items[:n], 1):
            opts = [
                str(r["Correct Answer"]).strip(),
                str(r["Incorrect Answer 1"]).strip(),
                str(r["Incorrect Answer 2"]).strip(),
                str(r["Incorrect Answer 3"]).strip(),
            ]
            correct_text = opts[0]
            rng.shuffle(opts)
            letter = "ABCD"[opts.index(correct_text)]
            q = (
                f"{str(r['Question']).strip()}\n\n"
                f"A) {opts[0]}\nB) {opts[1]}\nC) {opts[2]}\nD) {opts[3]}"
            )
            rows.append({"idx": i, "question": q, "answer": letter})
    except Exception:
        ds = load_dataset("fingertap/GPQA-Diamond", split="test")
        items = list(ds)
        rng.shuffle(items)
        for i, r in enumerate(items[:n], 1):
            rows.append({
                "idx": i,
                "question": str(r["question"]).strip(),
                "answer": str(r["answer"]).strip().upper()[0],
            })
    return rows


def extract_choice(text: str) -> str | None:
    boxed = re.findall(r"\\boxed\{\s*([A-D])\s*\}", text, re.IGNORECASE)
    if boxed:
        return boxed[-1].upper()
    m = re.findall(r"(?:final\s+answer|answer)\s*(?:is|:|=)\s*\*{0,2}\(?([A-D])\)?\*{0,2}\b", text, re.IGNORECASE)
    if m:
        return m[-1].upper()
    m2 = re.findall(r"\b([A-D])\b", text)
    return m2[-1].upper() if m2 else None


def query_ollama(model: str, question: str, max_tokens: int = 1024) -> tuple[str, float, dict]:
    prompt = (
        "Answer the following graduate-level science multiple-choice question concisely. "
        "End with your final choice letter inside \\boxed{A}, \\boxed{B}, \\boxed{C}, or \\boxed{D}.\n\n"
        f"{question}"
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
    with urllib.request.urlopen(req, timeout=180) as resp:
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
    ap.add_argument("--n", type=int, default=50)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rows = load_gpqa_diamond(n=args.n, seed=args.seed)
    print(f"=== GPQA Diamond (n={len(rows)}, seed={args.seed}) | Model: {args.model} ===", flush=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    safe_name = re.sub(r"[^A-Za-z0-9_.-]+", "_", args.model)
    out_file = OUT_DIR / f"gpqa_diamond_{safe_name}.jsonl"

    correct = 0
    total_sec = 0.0
    results = []
    for r in rows:
        reply, sec, meta = query_ollama(args.model, r["question"])
        total_sec += sec
        pred = extract_choice(reply)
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
        print(f"  [{r['idx']:2d}/{len(rows)}] {'PASS' if ok else 'FAIL'} | exp={r['answer']} pred={str(pred):>4s} | {sec:5.1f}s | done={meta.get('done_reason')}", flush=True)

    with out_file.open("w", encoding="utf-8") as fh:
        for rec in results:
            fh.write(json.dumps(rec) + "\n")

    print(f"\nSUMMARY ({args.model}): {correct}/{len(rows)} ({100.0 * correct / len(rows):.1f}%) | avg {total_sec / len(rows):.1f}s/q | saved -> {out_file}", flush=True)


if __name__ == "__main__":
    main()

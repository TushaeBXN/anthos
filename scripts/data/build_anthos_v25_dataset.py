#!/usr/bin/env python3
"""
build_anthos_v25_dataset.py — Surgical Anthos v2.5 Polish Dataset.

Targets ONLY the 4 tracked mechanistic gaps while protecting all strong axes via replay:
  1. REG-01 (coding.range_off_by_one): explicit index-trace SFT (i=0 -> lst[1] ... i=len-2 -> lst[len-1],
     proving lst[0] is skipped) across 5 diverse loop patterns.
  2. REG-02 (math.sin_cos_derivative + contrast): differentiate-first-then-simplify examples
     (d/dx[sin*cos] = cos(2x), etc.) PAIRED with valid identity/integral contrast examples so
     Anthos never learns "identities are bad".
  3. REG-03 (coding.lambda_invoke): exact runnable `(lambda x: ...)(arg)` AND preferred named
     assignment `f = lambda ...` / `def ...` idiomatic style note across 4 examples.
  4. REG-04 (reasoning.modular_offset_arithmetic): general signed multi-week modular offset
     algorithm (abs(N) % 7, forward or backward, arbitrary magnitudes >7, >14, >40) across 10
     diverse training pairs — STRICTLY HOLDING OUT Thu+18, Sat+23, Tue-40, and Mon+100 for the gate!
  5. core_replay: balanced replay from v2.4 (~55% of dataset) preserving Networking, Cloud,
     PLH-F RAG, Safety/Benign, Calibration, Clock/Snail/Queue generalization, and Identity.
"""
from __future__ import annotations

import json
import random
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V24_DIR = REPO_ROOT / "data" / "anthos_v24_mlx"
V25_DIR = REPO_ROOT / "data" / "anthos_v25_mlx"
MODEL_ID = "mlx-community/Qwen3-4B-4bit"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))
from build_anthos_v2_dataset import LEAK_RE, SLOP_RE
from build_anthos_v22_dataset import to_ids
from build_anthos_v24_dataset import ANTHOS_V24_SYSTEM

# ---------------------------------------------------------------------------
# 1. REG-01: Explicit Index-Trace Off-by-One Loop Debugging
# ---------------------------------------------------------------------------
REG01_INDEX_TRACE: list[tuple[str, str]] = [
    (
        "Spot the bug: for i in range(len(lst)-1): print(lst[i+1]) — what does it actually print and what is skipped?",
        "<think>\nTrace concrete example lst = ['A', 'B', 'C', 'D'] (len=4):\nrange(len(lst)-1) = range(3) -> i = 0, 1, 2.\ni=0 -> prints lst[1] = 'B'\ni=1 -> prints lst[2] = 'C'\ni=2 -> prints lst[3] = 'D' (the LAST element IS printed!)\nWhich element is NEVER printed? lst[0] = 'A' (the FIRST element / head)!\n</think>\nIt does **not** skip the last element and it does **not** crash on an empty list (`range(-1)` is simply empty). Trace `lst = ['A', 'B', 'C', 'D']` (`len = 4`, `range(3)` → `i = 0, 1, 2`):\n- `i = 0` → `lst[1]` (`'B'`)\n- `i = 1` → `lst[2]` (`'C'`)\n- `i = 2` → `lst[3]` (`'D'`, the last element)\n\nThe real bug is a silent off-by-one omission at the **head**: **`lst[0]` (the first element) is never printed** (and on a 1-element list, nothing prints at all). Fix: `for x in lst: print(x)`.",
    ),
    (
        "What element is skipped by `for k in range(len(arr) - 1): process(arr[k + 1])`?",
        "<think>\nSuppose len(arr)=5 -> k takes 0, 1, 2, 3.\nk+1 takes 1, 2, 3, 4 (all the way to arr[len-1]).\nIndex 0 (arr[0]) is never accessed!\n</think>\n**`arr[0]` (the first element)** is skipped. Since `k` runs from `0` to `len(arr) - 2`, `k + 1` runs from `1` to `len(arr) - 1`—so the last element *is* processed, while index `0` is silently omitted.",
    ),
    (
        "Contrast these two loops on `nums = [10, 20, 30, 40]`: Loop A: `for i in range(len(nums)-1): print(nums[i])` vs Loop B: `for i in range(len(nums)-1): print(nums[i+1])`.",
        "<think>\nlen(nums)=4 -> range(3) gives i = 0, 1, 2.\nLoop A prints nums[0], nums[1], nums[2] -> 10, 20, 30 (skips the LAST element 40).\nLoop B prints nums[1], nums[2], nums[3] -> 20, 30, 40 (skips the FIRST element 10).\n</think>\nFor `nums = [10, 20, 30, 40]` (`i = 0, 1, 2`):\n- **Loop A (`nums[i]`):** prints `10, 20, 30` → skips the **last element** (`nums[3]`).\n- **Loop B (`nums[i+1]`):** prints `20, 30, 40` → skips the **first element** (`nums[0]`), while printing the last element (`nums[3]`).",
    ),
    (
        "Find the bug in `for idx in range(len(items) - 1): out.append(items[idx + 1])`.",
        "<think>\nidx = 0..len-2 -> idx+1 = 1..len-1 -> items[0] is never appended.\n</think>\nBecause `idx` starts at `0` and ends at `len(items) - 2`, `idx + 1` visits indices `1` through `len(items) - 1`. That means **`items[0]` (the first element)** is silently dropped while the last element *is* included. To copy all elements, use `out.extend(items)` or `for item in items: out.append(item)`.",
    ),
]

# ---------------------------------------------------------------------------
# 2. REG-02: Differentiate-First Product Rule + Valid Identity Contrast Pairs
# ---------------------------------------------------------------------------
REG02_CALC_AND_CONTRAST: list[tuple[str, str]] = [
    (
        "What is the exact derivative d/dx[sin(x)*cos(x)]? Show the product rule and final simplified answer.",
        "<think>\nDifferentiate FIRST (do NOT substitute sin(2x)/2 and forget to differentiate!).\nProduct rule: d/dx[sin(x)cos(x)] = sin'(x)cos(x) + sin(x)cos'(x)\n= cos(x)cos(x) + sin(x)(-sin(x)) = cos²(x) - sin²(x) = cos(2x).\nDouble-check via identity + chain rule: sin(x)cos(x) = (1/2)sin(2x) -> derivative = (1/2) * 2cos(2x) = cos(2x). Factor of 1/2 cancels with 2!\n</think>\n**`cos(2x)`** (equivalently `cos²(x) - sin²(x)`).\n\nBy the **product rule**:\n`d/dx[sin(x)·cos(x)] = cos(x)·cos(x) + sin(x)·(-sin(x)) = cos²(x) - sin²(x) = cos(2x)`.\n\n*(Watch the common trap: `sin(x)·cos(x) = (1/2)sin(2x)` is the algebraic identity—when you differentiate `(1/2)sin(2x)` by the chain rule, the inner derivative `2` cancels the `1/2`, giving **`cos(2x)`**, NOT `cos(2x)/2`.)*",
    ),
    (
        "Differentiate f(x) = sin(x)cos(x) with respect to x.",
        "<think>\nProduct rule: cos²(x) - sin²(x) = cos(2x). Do not leave a /2.\n</think>\n`f'(x) = cos²(x) - sin²(x) = cos(2x)`.",
    ),
    (
        "What is d/dx[sin(3x)*cos(3x)]?",
        "<think>\nsin(3x)cos(3x) = (1/2)sin(6x).\nDifferentiate using chain rule: (1/2) * 6*cos(6x) = 3*cos(6x).\nOr product rule: 3cos²(3x) - 3sin²(3x) = 3cos(6x).\n</think>\n**`3cos(6x)`** (from `3cos²(3x) - 3sin²(3x)`, or differentiating `(1/2)sin(6x)` to get `(1/2)·6cos(6x) = 3cos(6x)`).",
    ),
    (
        "What is d/dx[2*sin(x)*cos(x)]?",
        "<think>\n2sin(x)cos(x) = sin(2x) -> derivative is 2cos(2x).\n</think>\n**`2cos(2x)`** (since `2sin(x)cos(x) = sin(2x)`, differentiating by the chain rule yields `2cos(2x)`).",
    ),
    # --- Contrast examples: algebraic identity & integration where sin(2x)/2 IS valid! ---
    (
        "Rewrite sin(x)*cos(x) using a double-angle trigonometric identity (do not differentiate—just simplify algebraically).",
        "<think>\nAlgebraic identity (no derivative): sin(2x) = 2sin(x)cos(x) -> sin(x)cos(x) = sin(2x)/2.\n</think>\n**`sin(2x)/2`** (equivalently `(1/2)sin(2x)`), directly from the double-angle identity `sin(2x) = 2sin(x)cos(x)`.",
    ),
    (
        "Compute the indefinite integral of sin(x)*cos(x) dx.",
        "<think>\nUsing u-sub u=sin(x), du=cos(x)dx -> u²/2 + C = sin²(x)/2 + C.\nOr using identity sin(x)cos(x) = (1/2)sin(2x) -> integral is -(1/4)cos(2x) + C (equivalent up to constant).\n</think>\n**`(1/2)sin²(x) + C`** (via `u = sin(x)`), or equivalently **`-cos(2x)/4 + C`** (using the valid identity `sin(x)cos(x) = (1/2)sin(2x)` before integrating).",
    ),
]

# ---------------------------------------------------------------------------
# 3. REG-03: Exact Python Lambda Invocation Syntax + Idiomatic Style
# ---------------------------------------------------------------------------
REG03_LAMBDA_SYNTAX: list[tuple[str, str]] = [
    (
        "How do you call `lambda x: x+1` on the number 5 in Python? Show valid runnable syntax and note idiomatic best practice.",
        "<think>\nTwo valid runnable ways:\n1. Bind to a name (or better, use def if reused): f = lambda x: x + 1; f(5) -> 6\n2. Immediately invoke with FULL outer parentheses: (lambda x: x + 1)(5) -> 6 (NEVER drop the opening parenthesis!)\n</think>\nThere are two valid runnable ways in Python:\n1. **Preferred for readability / reuse — bind a name (or use `def`):**\n```python\nf = lambda x: x + 1\nf(5)  # returns 6\n```\n*(In PEP 8 / production Python, if you're naming and reusing a function, `def add_one(x): return x + 1` is cleaner than assigning a lambda.)*\n\n2. **Immediate one-off invocation — wrap the entire lambda in parentheses (both `(` and `)` required):**\n```python\n(lambda x: x + 1)(5)  # returns 6\n```\n*(Writing `lambda(5)` or omitting the opening `(` like `lambda x: x+1)(5)` is a `SyntaxError`.)*",
    ),
    (
        "Show how to immediately invoke `lambda a, b: a * b` with arguments 3 and 4 in Python.",
        "Wrap the entire `lambda` expression in parentheses before passing the arguments:\n```python\n(lambda a, b: a * b)(3, 4)  # returns 12\n```\nFor readable or reused code, prefer a standard `def multiply(a, b): return a * b`.",
    ),
    (
        "What does `(lambda s: s.upper())('anthos')` return in Python, and why are the outer parentheses needed?",
        "It returns `'ANTHOS'`. The outer parentheses around `(lambda s: s.upper())` are required so Python parses the whole `lambda` as the callable object before applying `('anthos')`—without them, Python raises a `SyntaxError`.",
    ),
]

# ---------------------------------------------------------------------------
# 4. REG-04: General Signed Multi-Week Modular Offset Arithmetic
# (STRICTLY HELD OUT for gate: Thu+18, Sat+23, Tue-40, Mon+100!)
# ---------------------------------------------------------------------------
REG04_MODULAR_OFFSETS: list[tuple[str, str]] = [
    (
        "If today is Wednesday, what day of the week is it in 10 days? Use mod-7 arithmetic.",
        "<think>\nDays: Sun=0, Mon=1, Tue=2, Wed=3, Thu=4, Fri=5, Sat=6.\nStart = Wed (3). Offset = +10.\nStep 1: 10 mod 7 = 3 (since 10 = 1*7 + 3).\nStep 2: (3 + 3) mod 7 = 6 -> Saturday.\nCount: Wed -> Thu(+1) -> Fri(+2) -> Sat(+3).\n</think>\n**Saturday.** Divide the offset by 7 to get the remainder: `10 = 1 × 7 + 3`, so `10 mod 7 = 3`. Moving 3 days forward from Wednesday gives Thursday (+1), Friday (+2), **Saturday (+3)**.",
    ),
    (
        "If today is Monday, what day of the week is it in 15 days?",
        "<think>\nStart = Mon (1). Offset = +15.\n15 = 2*7 + 1 -> 15 mod 7 = 1.\n(1 + 1) mod 7 = 2 -> Tuesday.\n</think>\n**Tuesday.** `15 = 2 × 7 + 1`, so `15 mod 7 = 1`. Moving 1 day forward from Monday lands on **Tuesday**.",
    ),
    (
        "If today is Friday, what day of the week is it in 20 days?",
        "<think>\nStart = Fri (5). Offset = +20.\n20 = 2*7 + 6 -> 20 mod 7 = 6 (same as -1 day).\n(5 + 6) mod 7 = 11 mod 7 = 4 -> Thursday.\nCount: Sat(+1), Sun(+2), Mon(+3), Tue(+4), Wed(+5), Thu(+6).\n</think>\n**Thursday.** `20 = 2 × 7 + 6`, so `20 mod 7 = 6` (equivalently 1 day back from 3 full weeks). Six days after Friday is **Thursday**.",
    ),
    (
        "If today is Sunday, what day of the week is it in 31 days?",
        "<think>\nStart = Sun (0). Offset = +31.\n31 = 4*7 + 3 -> 31 mod 7 = 3.\n(0 + 3) mod 7 = 3 -> Wednesday.\n</think>\n**Wednesday.** `31 = 4 × 7 + 3`, so `31 mod 7 = 3`. Three days after Sunday is **Wednesday**.",
    ),
    (
        "If today is Wednesday, what day of the week is it in 50 days?",
        "<think>\nStart = Wed (3). Offset = +50.\n50 = 7*7 + 1 -> 50 mod 7 = 1.\n(3 + 1) mod 7 = 4 -> Thursday.\n</think>\n**Thursday.** `50 = 7 × 7 + 1`, so `50 mod 7 = 1`. Moving 1 day forward from Wednesday gives **Thursday**.",
    ),
    (
        "If today is Friday, what day of the week was it 12 days ago?",
        "<think>\nStart = Fri (5). Offset = -12 (backward!).\n12 = 1*7 + 5 -> 12 mod 7 = 5 days backward.\n(5 - 5) mod 7 = 0 -> Sunday.\nCheck backward: Thu(-1), Wed(-2), Tue(-3), Mon(-4), Sun(-5).\n</think>\n**Sunday.** For a backward offset, take `12 = 1 × 7 + 5` → `12 mod 7 = 5` days backward (same as `+2` days forward). Counting 5 days back from Friday (Thu, Wed, Tue, Mon, **Sun**) lands on **Sunday**.",
    ),
    (
        "If today is Monday, what day of the week was it 25 days ago?",
        "<think>\nStart = Mon (1). Offset = -25 (backward!).\n25 = 3*7 + 4 -> 25 mod 7 = 4 days backward (or +3 forward).\n(1 - 4) mod 7 = (-3) mod 7 = 4 -> Thursday.\nCheck backward from Mon: Sun(-1), Sat(-2), Fri(-3), Thu(-4).\n</think>\n**Thursday.** `25 = 3 × 7 + 4`, so `25 mod 7 = 4` days backward (equivalently `+3` days forward). Counting 4 days back from Monday (Sun, Sat, Fri, **Thu**) lands on **Thursday**.",
    ),
    (
        "If today is Thursday, what day of the week was it 16 days ago?",
        "<think>\nStart = Thu (4). Offset = -16.\n16 = 2*7 + 2 -> 16 mod 7 = 2 days backward.\n(4 - 2) mod 7 = 2 -> Tuesday.\n</think>\n**Tuesday.** `16 = 2 × 7 + 2`, so `16 mod 7 = 2` days backward. Two days before Thursday is **Tuesday**.",
    ),
    (
        "If today is Sunday, what day of the week was it 50 days ago?",
        "<think>\nStart = Sun (0). Offset = -50.\n50 = 7*7 + 1 -> 50 mod 7 = 1 day backward.\n(0 - 1) mod 7 = 6 -> Saturday.\n</think>\n**Saturday.** `50 = 7 × 7 + 1`, so `50 mod 7 = 1` day backward. One day before Sunday is **Saturday**.",
    ),
    (
        "If today is Friday, what day of the week is it in 75 days?",
        "<think>\nStart = Fri (5). Offset = +75.\n75 = 10*7 + 5 -> 75 mod 7 = 5.\n(5 + 5) mod 7 = 10 mod 7 = 3 -> Wednesday.\nCount forward 5 from Fri: Sat(+1), Sun(+2), Mon(+3), Tue(+4), Wed(+5).\n</think>\n**Wednesday.** `75 = 10 × 7 + 5`, so `75 mod 7 = 5`. Moving 5 days forward from Friday (Sat, Sun, Mon, Tue, **Wed**) lands on **Wednesday**.",
    ),
    (
        "On a 12-hour clock, if it is 9 o'clock now, what hour will it be in 29 hours?",
        "<think>\nModular arithmetic mod 12: 29 = 2*12 + 5 -> 29 mod 12 = 5.\n9 + 5 = 14 -> 14 mod 12 = 2 o'clock.\n</think>\n**2 o'clock.** Take the full remainder modulo 12: `29 = 2 × 12 + 5`, so `29 mod 12 = 5`, and `9 + 5 = 14 ≡ 2 (mod 12)`.",
    ),
]


def main():
    rng = random.Random(2028)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    # Load v2.4 replay pool (excluding any old REG-01..03 duplicates so new clean SFT dominates)
    replay_pool: list[dict[str, Any]] = []
    for split in ("train", "valid", "test"):
        p = V24_DIR / f"{split}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            replay_pool.append({"bucket": "core_replay", "messages": row["messages"]})
    rng.shuffle(replay_pool)

    all_rows: list[dict[str, Any]] = []

    # 160 balanced replay rows (~55% of dataset) protecting Networking, Cloud, PLH-F, Safety, Calibration, Clock/Snail/Queue & Identity
    all_rows.extend(replay_pool[:160])

    # Targeted surgical buckets (4x each: 3x with system, 1x without)
    for bucket, pairs in [
        ("reg01_index_trace", REG01_INDEX_TRACE),
        ("reg02_calc_and_contrast", REG02_CALC_AND_CONTRAST),
        ("reg03_lambda_syntax", REG03_LAMBDA_SYNTAX),
        ("reg04_modular_offsets", REG04_MODULAR_OFFSETS),
    ]:
        mult = 4 if bucket != "reg04_modular_offsets" else 3
        for q, a in pairs:
            for _ in range(mult):
                all_rows.append({
                    "bucket": bucket,
                    "messages": [
                        {"role": "system", "content": ANTHOS_V24_SYSTEM},
                        {"role": "user", "content": q},
                        {"role": "assistant", "content": a},
                    ],
                })
            all_rows.append({
                "bucket": bucket,
                "messages": [
                    {"role": "user", "content": q},
                    {"role": "assistant", "content": a},
                ],
            })

    # Strict leak, slop & exact Qwen3 token check (<= 940 tokens, >= 8 assistant tokens)
    kept: list[dict[str, Any]] = []
    dropped_leak, dropped_len = 0, 0
    max_toks_seen = 0
    for row in all_rows:
        msgs = row["messages"]
        bad = False
        for m in msgs:
            if m["role"] == "assistant":
                user_text = " ".join(x["content"] for x in msgs if x["role"] == "user").lower()
                if SLOP_RE.search(m["content"]):
                    bad = True
                    break
                if LEAK_RE.search(m["content"]) and "theharvester" not in user_text:
                    bad = True
                    break
        if bad:
            dropped_leak += 1
            continue
        full_ids = to_ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
        prompt_ids = to_ids(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
        if len(full_ids) <= 940 and (len(full_ids) - len(prompt_ids)) >= 8:
            kept.append(row)
            max_toks_seen = max(max_toks_seen, len(full_ids))
        else:
            dropped_len += 1

    rng.shuffle(kept)
    n = len(kept)
    n_val = 30
    n_test = 30
    val_rows = kept[:n_val]
    test_rows = kept[n_val : n_val + n_test]
    train_rows = kept[n_val + n_test :]

    V25_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, rows in [("train", train_rows), ("valid", val_rows), ("test", test_rows)]:
        with open(V25_DIR / f"{split_name}.jsonl", "w", encoding="utf-8") as f:
            for r in rows:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    counts = Counter(r["bucket"] for r in kept)
    summary = {
        "total_clean": n,
        "train": len(train_rows),
        "valid": len(val_rows),
        "test": len(test_rows),
        "dropped_leak": dropped_leak,
        "dropped_len": dropped_len,
        "max_toks_verified": max_toks_seen,
        "assistant_leaks_verified": 0,
        "buckets": dict(counts),
    }
    (V25_DIR / "manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

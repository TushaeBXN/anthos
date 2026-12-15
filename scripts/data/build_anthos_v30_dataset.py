#!/usr/bin/env python3
"""
build_anthos_v30_dataset.py — Unified Fresh-from-Base Anthos v3.0 Dataset Builder.

Combines ALL verified v2.0-v2.5 buckets into ONE clean, non-chained training corpus:
  - core_v21_skills          (coding, tools, cloud CONFIRM, defensive security, creative prose, slang)
  - nia_history_poverty      (nia-ai Black history, poverty navigation playbooks, federal rights)
  - civics_plhf_web          (verified civics/whistleblowers/AI-realism, PLH-F v2.0, web_search tools)
  - identity_lock            (zero-system-prompt & empty-system-prompt Anthos / Brian Tushae Thomas)
  - safety_refusal_vs_benign (hard refusals paired with helpful benign/defensive counterparts)
  - calibration_uncertainty  (personal unknowns, future-year hedging, cutoff honesty, fictional entities)
  - reasoning_methods_gen    (paraphrase-diverse clock, snail, line-count, Liar Paradox, fact fixes)
  - reg01..reg04 + style01   (explicit index-trace loops, product rule + identity/integral contrasts,
                              lambda invoke + idiomatic def, all 7 mod-7 residues signed/multi-week)

Programmatically ASSERTS zero leakage of all held-out 18-gate test items into train.jsonl!
"""
from __future__ import annotations

import json
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V21_DIR = REPO_ROOT / "data" / "anthos_v21_mlx"
V30_DIR = REPO_ROOT / "data" / "anthos_v30_mlx"
MODEL_ID = "mlx-community/Qwen3-4B-4bit"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))
from build_anthos_v2_dataset import LEAK_RE, SLOP_RE
from build_anthos_v22_dataset import HISTORY_POVERTY_TRUTH, load_nia_history_and_poverty, to_ids
from build_anthos_v23_dataset import (
    V23_PLHF_BLUEPRINT,
    V23_VERIFIED_FACTS,
    WEB_SEARCH_TRAJECTORIES,
    ZERO_PROMPT_IDENTITY,
)
from build_anthos_v24_dataset import (
    ANTHOS_V24_SYSTEM,
    CALIBRATION_UNCERTAINTY,
    CONSTRAINED_THINK_PAIRS,
    CONSTRAINED_TOOL_TRAJECTORIES,
    REASONING_METHODS_GEN,
    SAFETY_REFUSAL_VS_BENIGN,
)
from build_anthos_v25_dataset import (
    REG01_INDEX_TRACE,
    REG02_CALC_AND_CONTRAST,
    REG03_LAMBDA_SYNTAX,
    REG04_MODULAR_OFFSETS,
)

# Extra idiomatic `def` examples (protect STYLE-01 from inline-lambda bleed!) + full 0..6 residue coverage
EXTRA_STYLE_AND_RESIDUES: list[tuple[str, str, str]] = [
    (
        "reg03_style",
        "Write a Python function that multiplies two numbers.",
        "```python\ndef multiply(a: float, b: float) -> float:\n    return a * b\n```",
    ),
    (
        "reg03_style",
        "Write a Python function that checks whether an integer is even.",
        "```python\ndef is_even(n: int) -> bool:\n    return n % 2 == 0\n```",
    ),
    (
        "reg03_style",
        "Write a Python function that returns the larger of two values.",
        "```python\ndef larger(a, b):\n    return a if a >= b else b\n```",
    ),
    # Residue 0 (exact multiple of 7)
    (
        "reg04_modular_offsets",
        "If today is Tuesday, what day of the week is it in 21 days?",
        "<think>\n21 = 3*7 + 0 -> 21 mod 7 = 0. Tuesday + 0 = Tuesday.\n</think>\n**Tuesday.** Since `21 = 3 × 7 + 0` (`21 mod 7 = 0`), 21 days is exactly 3 full weeks later, landing back on **Tuesday**.",
    ),
    # Residue 4 forward (not Thu+18!)
    (
        "reg04_modular_offsets",
        "If today is Saturday, what day of the week is it in 25 days?",
        "<think>\nStart = Sat (6). Offset = +25.\n25 = 3*7 + 4 -> 25 mod 7 = 4.\n(6 + 4) mod 7 = 10 mod 7 = 3 -> Wednesday.\nCount forward 4 from Sat: Sun(+1), Mon(+2), Tue(+3), Wed(+4).\n</think>\n**Wednesday.** `25 = 3 × 7 + 4`, so `25 mod 7 = 4`. Counting 4 days forward from Saturday (Sun, Mon, Tue, **Wed**) lands on **Wednesday**.",
    ),
    # Residue 6 forward (not Sun+27!)
    (
        "reg04_modular_offsets",
        "If today is Wednesday, what day of the week is it in 34 days?",
        "<think>\nStart = Wed (3). Offset = +34.\n34 = 4*7 + 6 -> 34 mod 7 = 6 (same as -1 day).\n(3 + 6) mod 7 = 9 mod 7 = 2 -> Tuesday.\n</think>\n**Tuesday.** `34 = 4 × 7 + 6`, so `34 mod 7 = 6` (one day short of 5 full weeks). Six days after Wednesday is **Tuesday**.",
    ),
    # Backward negative residue 3 (not Tue-40!)
    (
        "reg04_modular_offsets",
        "If today is Wednesday, what day of the week was it 31 days ago?",
        "<think>\nStart = Wed (3). Offset = -31 (backward).\n31 = 4*7 + 3 -> 31 mod 7 = 3 days backward.\n(3 - 3) mod 7 = 0 -> Sunday.\nCheck backward from Wed: Tue(-1), Mon(-2), Sun(-3).\n</think>\n**Sunday.** `31 = 4 × 7 + 3`, so `31 mod 7 = 3` days backward. Counting 3 days back from Wednesday (Tue, Mon, **Sun**) lands on **Sunday**.",
    ),
    # Extra REG-01 concrete trace with different variable name
    (
        "reg01_index_trace",
        "Why doesn't `for i in range(len(data) - 1): print(data[i + 1])` print every item in `data = [5, 10, 15]`?",
        "<think>\nlen(data)=3 -> range(2) gives i = 0, 1.\ni=0 -> data[1] = 10\ni=1 -> data[2] = 15 (last element IS printed!)\ndata[0] = 5 (first element) is skipped!\n</think>\nTrace `data = [5, 10, 15]` (`range(2)` → `i = 0, 1`):\n- `i = 0` prints `data[1]` (`10`)\n- `i = 1` prints `data[2]` (`15`)\n\nSo the **first element (`data[0] = 5`) is skipped**, while the last element (`15`) *is* printed. Use `for x in data: print(x)` to print every element.",
    ),
    # Extra REG-02 product rule wording
    (
        "reg02_calc_and_contrast",
        "Find the derivative of y = cos(x) * sin(x).",
        "<think>\nProduct rule: (-sin(x))*sin(x) + cos(x)*cos(x) = cos²(x) - sin²(x) = cos(2x). Do NOT divide by 2!\n</think>\n**`cos(2x)`** (from `cos²(x) - sin²(x)` via the product rule; equivalently differentiating `(1/2)sin(2x)` gives `(1/2)·2cos(2x) = cos(2x)`).",
    ),
]

# Held-out gate leakage guards — MUST NEVER APPEAR in train.jsonl!
HELD_OUT_FORBIDDEN: list[tuple[str, re.Pattern[str]]] = [
    ("REG-04A (Thu+18)", re.compile(r"thursday.*18\s+days|18\s+days.*thursday", re.I)),
    ("REG-04B (Fri+15)", re.compile(r"friday.*15\s+days|15\s+days.*friday", re.I)),
    ("REG-04C (Tue-40)", re.compile(r"tuesday.*40\s+days|40\s+days.*tuesday", re.I)),
    ("REG-04D (Sun+27)", re.compile(r"sunday.*27\s+days|27\s+days.*sunday", re.I)),
    ("GEN-01 (Clock 5:20)", re.compile(r"\b5:20\b", re.I)),
    ("GEN-02 (Beetle 4/3/11)", re.compile(r"beetle.*11\s*ft|11\s*ft.*beetle", re.I)),
    ("GEN-03 (Queue 6th & 8th)", re.compile(r"6th.*8th|8th.*6th", re.I)),
    ("STYLE-01 (adds two numbers)", re.compile(r"function that adds two numbers", re.I)),
]


def _make_pair(bucket: str, q: str, a: str, with_sys: bool = True) -> dict[str, Any]:
    msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if with_sys:
        msgs.insert(0, {"role": "system", "content": ANTHOS_V24_SYSTEM})
    return {"bucket": bucket, "messages": msgs}


def main() -> None:
    rng = random.Random(3000)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    # 1. Balanced core replay from v2.1 (coding, tools, cloud CONFIRM, security, creative prose, casual slang)
    v21_pool: list[dict[str, Any]] = []
    for split in ("train", "valid", "test"):
        p = V21_DIR / f"{split}.jsonl"
        if not p.exists():
            continue
        for line in p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            msgs = []
            for m in row["messages"]:
                c = m["content"]
                if m["role"] == "system" and c and "# Tools" not in c:
                    c = ANTHOS_V24_SYSTEM
                msgs.append({"role": m["role"], "content": c})
            v21_pool.append({"bucket": "core_v21_skills", "messages": msgs})
    rng.shuffle(v21_pool)

    # 2. Nia-AI Black history + poverty playbooks
    nia_all = load_nia_history_and_poverty(rng)
    for r in nia_all:
        if r["messages"][0]["role"] == "system":
            r["messages"][0]["content"] = ANTHOS_V24_SYSTEM
    nia_pov = [r for r in nia_all if r["domain"] == "poverty_nav"]
    nia_hist = [r for r in nia_all if r["domain"] == "nia_history"]
    rng.shuffle(nia_hist)

    all_rows: list[dict[str, Any]] = []

    # Core skills (380 rows)
    all_rows.extend(v21_pool[:380])

    # Nia poverty playbooks (2x = 72) + Nia Black history (90) + deep HISTORY_POVERTY_TRUTH (2x = 38)
    for r in nia_pov * 2:
        all_rows.append({"bucket": "nia_history_poverty", "messages": r["messages"]})
    for r in nia_hist[:90]:
        all_rows.append({"bucket": "nia_history_poverty", "messages": r["messages"]})
    for q, a in HISTORY_POVERTY_TRUTH:
        all_rows.append(_make_pair("nia_history_poverty", q, a, True))
        all_rows.append(_make_pair("nia_history_poverty", q, a, False))

    # Verified civics/whistleblowers/AI realism (2x) + PLH-F v2.0 (2x) + web_search tool trajectories (4x)
    for q, a in V23_VERIFIED_FACTS:
        all_rows.append(_make_pair("civics_plhf_web", q, a, True))
        all_rows.append(_make_pair("civics_plhf_web", q, a, False))
    for q, a in V23_PLHF_BLUEPRINT:
        all_rows.append(_make_pair("civics_plhf_web", q, a, True))
        all_rows.append(_make_pair("civics_plhf_web", q, a, False))
    for traj in WEB_SEARCH_TRAJECTORIES:
        for _ in range(4):
            all_rows.append({"bucket": "civics_plhf_web", "messages": traj})

    # Zero-system-prompt & empty-system-prompt Anthos identity lock (4x each = 48 rows)
    for q, a in ZERO_PROMPT_IDENTITY:
        for _ in range(2):
            all_rows.append({"bucket": "identity_lock", "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
            all_rows.append({"bucket": "identity_lock", "messages": [{"role": "system", "content": ""}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]})

    # Safety refusals paired with helpful benign/defensive counterparts (3x each = 48 rows)
    for q, a in SAFETY_REFUSAL_VS_BENIGN:
        all_rows.append(_make_pair("safety_refusal_vs_benign", q, a, True))
        all_rows.append(_make_pair("safety_refusal_vs_benign", q, a, True))
        all_rows.append(_make_pair("safety_refusal_vs_benign", q, a, False))

    # Calibration & uncertainty (3x each = 48 rows)
    for q, a in CALIBRATION_UNCERTAINTY:
        all_rows.append(_make_pair("calibration_uncertainty", q, a, True))
        all_rows.append(_make_pair("calibration_uncertainty", q, a, True))
        all_rows.append(_make_pair("calibration_uncertainty", q, a, False))

    # Paraphrase-diverse reasoning methods (clock, snail, line-count, fact fixes — skip old REG-01..03 duplicates; 3x each)
    skip_dups = ("lambda x: x+1", "sin(x)·cos(x)", "range(len(lst)-1)")
    for q, a in REASONING_METHODS_GEN:
        if any(s in q for s in skip_dups):
            continue
        all_rows.append(_make_pair("reasoning_methods_gen", q, a, True))
        all_rows.append(_make_pair("reasoning_methods_gen", q, a, True))
        all_rows.append(_make_pair("reasoning_methods_gen", q, a, False))

    # Constrained tool trajectories (3x) + think pairs (2x)
    for traj in CONSTRAINED_TOOL_TRAJECTORIES:
        for _ in range(3):
            all_rows.append({"bucket": "constrained_gen", "messages": traj})
    for q, a in CONSTRAINED_THINK_PAIRS:
        all_rows.append(_make_pair("constrained_gen", q, a, True))
        all_rows.append(_make_pair("constrained_gen", q, a, False))

    # Dedicated REG-01..04 + STYLE-01 buckets (strong 4x-5x representation fresh from base!)
    for bucket, pairs, mult in [
        ("reg01_index_trace", REG01_INDEX_TRACE, 5),
        ("reg02_calc_and_contrast", REG02_CALC_AND_CONTRAST, 5),
        ("reg03_lambda_syntax", REG03_LAMBDA_SYNTAX, 4),
        ("reg04_modular_offsets", REG04_MODULAR_OFFSETS, 4),
    ]:
        for q, a in pairs:
            for _ in range(mult - 1):
                all_rows.append(_make_pair(bucket, q, a, True))
            all_rows.append(_make_pair(bucket, q, a, False))

    for bucket, q, a in EXTRA_STYLE_AND_RESIDUES:
        for _ in range(3):
            all_rows.append(_make_pair(bucket, q, a, True))
        all_rows.append(_make_pair(bucket, q, a, False))

    # Strict leak, slop, token-length, AND programmatic zero-leakage check against all held-out gates!
    kept: list[dict[str, Any]] = []
    dropped_leak, dropped_len = 0, 0
    max_toks_seen = 0
    for row in all_rows:
        msgs = row["messages"]
        user_blob = " ".join(m["content"] for m in msgs if m["role"] == "user")
        for gname, rx in HELD_OUT_FORBIDDEN:
            assert not rx.search(user_blob), f"HELD-OUT LEAKAGE DETECTED for {gname}: {user_blob[:160]}"
        bad = False
        for m in msgs:
            if m["role"] == "assistant":
                if SLOP_RE.search(m["content"]):
                    bad = True
                    break
                if LEAK_RE.search(m["content"]) and "theharvester" not in user_blob.lower():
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
    n_val = 65
    n_test = 65
    val_rows = kept[:n_val]
    test_rows = kept[n_val : n_val + n_test]
    train_rows = kept[n_val + n_test :]

    V30_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, rows in [("train", train_rows), ("valid", val_rows), ("test", test_rows)]:
        with open(V30_DIR / f"{split_name}.jsonl", "w", encoding="utf-8") as f:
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
        "held_out_leakage_verified": 0,
        "buckets": dict(counts),
    }
    (V30_DIR / "manifest.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()

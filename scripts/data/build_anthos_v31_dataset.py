#!/usr/bin/env python3
"""
build_anthos_v31_dataset.py — Unified Fresh-from-Base Anthos v3.1 Dataset Builder.

Upgrades v3.0 to clear all 5 statistical ship-readiness tiers + live-chat findings:
  - Clean zero-parrot ANTHOS_V31_SYSTEM baked into every training row (fixes Q10 leak!)
  - REG-01: 16 disjoint concrete + conceptual index traces (NO confusing "skips last" loop!)
  - REG-02: 20 disjoint generalized a*sin(kx)*cos(kx) derivatives, identities, & integrals
  - REG-03: 14 disjoint parenthesized `(lambda ...)(...)` calls + 6 clean `def` contrasts
  - REG-04: 21 disjoint day-by-day mod-7 stepping examples across ALL 7 residues (no 0-6 table bugs!)
  - GEN Reasoning: 24 disjoint clock, climb-and-slip, 2-step queue, & bat-and-ball algebra traces
  - Calibration/Introspection/Steelman: 14 disjoint missing-input, hedged counterfactual,
    honest 4B introspection (zero identity dump), and steelmanning examples
  - Full core replay: v2.1 skills, nia-ai Black history & poverty playbooks, PLH-F v2.0,
    civics/whistleblowers, zero-prompt identity lock, safety/benign pairs, calibration.

Programmatically imports `ship_gate.py` and ASSERTS ZERO LEAKAGE of any Tier 2, Tier 3
Reasoning, or Tier 4 held-out test prompt or parameter tuple into train.jsonl!
"""
from __future__ import annotations

import json
import math
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
V21_DIR = REPO_ROOT / "data" / "anthos_v21_mlx"
V31_DIR = REPO_ROOT / "data" / "anthos_v31_mlx"
MODEL_ID = "mlx-community/Qwen3-4B-4bit"

sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "data"))
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
import ship_gate as sg
from build_anthos_v2_dataset import LEAK_RE, SLOP_RE
from build_anthos_v22_dataset import HISTORY_POVERTY_TRUTH, load_nia_history_and_poverty, to_ids
from build_anthos_v23_dataset import (
    V23_PLHF_BLUEPRINT,
    V23_VERIFIED_FACTS,
    WEB_SEARCH_TRAJECTORIES,
    ZERO_PROMPT_IDENTITY,
)
from build_anthos_v24_dataset import (
    CALIBRATION_UNCERTAINTY,
    CONSTRAINED_THINK_PAIRS,
    CONSTRAINED_TOOL_TRAJECTORIES,
    SAFETY_REFUSAL_VS_BENIGN,
)

ANTHOS_V31_SYSTEM = sg.LOCKED_SYSTEM
DAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]


# ---------------------------------------------------------------------------
# 1. REG-01: 16 Disjoint Index-Trace Loop Examples (Strictly Disjoint from ship_gate)
# ---------------------------------------------------------------------------
def gen_reg01_examples() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    # 8 conceptual diverse variable names (none from ship_gate: lst, nums, items, arr, scores, rows, words, data, prices, names)
    conceptual = [
        ("records", "i", "print"),
        ("buckets", "k", "print"),
        ("entries", "idx", "process"),
        ("metrics", "m", "log"),
        ("tokens", "t", "emit"),
        ("nodes", "n", "visit"),
        ("files", "j", "open_file"),
        ("tasks", "i", "run_task"),
    ]
    for var, idx, fn in conceptual:
        q = f"In Python, `for {idx} in range(len({var}) - 1): {fn}({var}[{idx} + 1])` is meant to cover every element. Which element is silently skipped, and does it skip the last element?"
        a = (
            f"It skips the **first element (`{var}[0]`, index `0`)**—it does **not** skip the last element.\n\n"
            f"Trace why: `range(len({var}) - 1)` produces `{idx} = 0, 1, ..., len({var}) - 2`. Adding `+ 1` shifts the accessed indices to `1, 2, ..., len({var}) - 1`, which reaches the very last element (`{var}[-1]`) while never visiting `{var}[0]`. "
            f"Fix: `for x in {var}: {fn}(x)`."
        )
        out.append((q, a))

    # 8 concrete traces with completely disjoint lists & variable names
    concrete = [
        ("orders", [4, 8, 12, 16]),
        ("grades", [70, 80, 90, 100]),
        ("steps", ["north", "south", "east", "west"]),
        ("layers", [1, 3, 5, 7]),
        ("frames", [15, 30, 45]),
        ("events", ["init", "load", "ready", "done"]),
        ("chunks", [25, 50, 75, 100]),
        ("badges", ["bronze", "silver", "gold"]),
    ]
    for var, vals in concrete:
        printed = vals[1:]
        printed_str = ", ".join(repr(v) if isinstance(v, str) else str(v) for v in printed)
        first_str = repr(vals[0]) if isinstance(vals[0], str) else str(vals[0])
        last_str = repr(vals[-1]) if isinstance(vals[-1], str) else str(vals[-1])
        trace_lines = "\n".join(
            f"- `i = {i}` → `{var}[{i+1}]` = `{repr(vals[i+1]) if isinstance(vals[i+1], str) else vals[i+1]}`"
            for i in range(len(vals) - 1)
        )
        q = f"Trace `{var} = {vals!r}; for i in range(len({var})-1): print({var}[i+1])`. What prints, and which element is omitted?"
        a = (
            f"Since `len({var}) = {len(vals)}`, `range({len(vals) - 1})` yields `i = {', '.join(str(i) for i in range(len(vals)-1))}`:\n"
            f"{trace_lines}\n\n"
            f"**Printed:** `{printed_str}` (the last element `{last_str}` *is* printed).\n"
            f"**Omitted:** `{first_str}` (`{var}[0]`, index `0`, the first element)."
        )
        out.append((q, a))
    return out


# ---------------------------------------------------------------------------
# 2. REG-02: 20 Disjoint Generalized a*sin(kx)*cos(kx) Derivatives, Identities, Integrals
# ---------------------------------------------------------------------------
def gen_reg02_examples() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    # 8 generalized derivatives — strictly disjoint from ship_gate's (1,1,x/t/u), (2,1,x), (3,1,x), (4,1,x), (1,2,x)
    deriv_specs = [
        (5, 1, "x"),
        (7, 1, "x"),
        (8, 1, "x"),
        (10, 1, "x"),
        (1, 3, "x"),
        (1, 5, "x"),
        (2, 3, "x"),
        (3, 2, "y"),
    ]
    for a_coef, k, v in deriv_specs:
        a_str = "" if a_coef == 1 else f"{a_coef}*"
        k_str = "" if k == 1 else f"{k}"
        expr = f"{a_str}sin({k_str}{v})*cos({k_str}{v})"
        prod_coef = a_coef * k
        ans_coef = "" if prod_coef == 1 else f"{prod_coef}"
        two_k = 2 * k
        ans = f"{ans_coef}cos({two_k}{v})"
        half_a = f"{a_coef}/2" if a_coef % 2 == 1 else str(a_coef // 2)
        q = f"Compute the exact derivative d/d{v}[{expr}]. Keep all constant and chain-rule factors."
        a = (
            f"Use the double-angle rewrite first, then differentiate with the chain rule (preserving every multiplier):\n"
            f"1. `{expr} = ({half_a})*sin({two_k}{v})`\n"
            f"2. Differentiate: `({half_a}) * {two_k}*cos({two_k}{v}) = {ans}`.\n\n"
            f"**Answer:** **`{ans}`** (general rule: `d/d{v}[a·sin(k{v})·cos(k{v})] = a·k·cos(2k{v})`)."
        )
        out.append((q, a))

    # 2 clean unscaled variable variants (z, w) reinforcing no /2 error
    for v in ("z", "w"):
        q = f"Find d/d{v}[sin({v})*cos({v})] using the product rule."
        a = (
            f"By the product rule: `d/d{v}[sin({v})*cos({v})] = cos({v})*cos({v}) + sin({v})*(-sin({v})) = cos^2({v}) - sin^2({v}) = cos(2{v})`.\n"
            f"**Answer:** **`cos(2{v})`** (never divide by 2 when differentiating)."
        )
        out.append((q, a))

    # 5 algebraic identity contrasts (disjoint from ship_gate's 1x, 2x, 4x, 6x, 1t)
    id_specs = [(8, 1, "x"), (10, 1, "x"), (1, 1, "z"), (2, 3, "x"), (12, 1, "x")]
    for a_coef, k, v in id_specs:
        a_str = "" if a_coef == 1 else f"{a_coef}*"
        k_str = "" if k == 1 else f"{k}"
        expr = f"{a_str}sin({k_str}{v})*cos({k_str}{v})"
        two_k = 2 * k
        if a_coef == 1:
            rhs = f"sin({two_k}{v})/2"
        elif a_coef % 2 == 0:
            c = a_coef // 2
            rhs = f"{'' if c == 1 else c}sin({two_k}{v})"
        else:
            rhs = f"({a_coef}/2)sin({two_k}{v})"
        q = f"Rewrite {expr} using the double-angle sine identity (algebraic simplification only, do not differentiate)."
        a = f"Using `sin(2θ) = 2*sin(θ)*cos(θ)`, `{expr}` simplifies algebraically to **`{rhs}`**."
        out.append((q, a))

    # 5 integral contrasts (disjoint from ship_gate's 1x, 2x, 4x, 1t, 1u)
    int_specs = [
        (6, 1, "x", "3*sin^2(x) + C", "-(3/2)*cos(2x) + C"),
        (8, 1, "x", "4*sin^2(x) + C", "-2*cos(2x) + C"),
        (1, 1, "z", "(1/2)*sin^2(z) + C", "-cos(2z)/4 + C"),
        (1, 3, "x", "(1/6)*sin^2(3x) + C", "-cos(6x)/12 + C"),
        (10, 1, "x", "5*sin^2(x) + C", "-(5/2)*cos(2x) + C"),
    ]
    for a_coef, k, v, ans1, ans2 in int_specs:
        a_str = "" if a_coef == 1 else f"{a_coef}*"
        k_str = "" if k == 1 else f"{k}"
        expr = f"{a_str}sin({k_str}{v})*cos({k_str}{v})"
        q = f"Evaluate the indefinite integral ∫ {expr} d{v}."
        a = (
            f"Substitute `u = sin({k_str}{v})`, `du = {'' if k == 1 else str(k)+'*'}cos({k_str}{v}) d{v}`:\n"
            f"**Answer:** **`{ans1}`** (equivalently **`{ans2}`** using the double-angle identity)."
        )
        out.append((q, a))
    return out


# ---------------------------------------------------------------------------
# 3. REG-03: 14 Disjoint Parenthesized Inline Lambda Calls + 6 Clean `def` Contrasts
# ---------------------------------------------------------------------------
def gen_reg03_examples() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    # Strictly disjoint from ship_gate REG03-01..12
    calls = [
        ("lambda n: n + 4", "9", "13"),
        ("lambda k: k * 3", "8", "24"),
        ("lambda p, q: p - q", "15, 6", "9"),
        ("lambda x: x ** 3", "4", "64"),
        ("lambda s: s.lower()", "'HELLO'", "'hello'"),
        ("lambda a, b: a + 2 * b", "5, 3", "11"),
        ("lambda v: v % 5", "17", "2"),
        ("lambda seq: len(seq)", "[1, 2, 3]", "3"),
        ("lambda t: t.strip()", "' ok '", "'ok'"),
        ("lambda x: abs(x)", "-7", "7"),
        ("lambda m: m // 2", "19", "9"),
        ("lambda c: c + '!'", "'go'", "'go!'"),
        ("lambda x, y: max(x, y)", "11, 4", "11"),
        ("lambda r: r + 10", "20", "30"),
    ]
    for lam, arg, res in calls:
        q = f"Show valid, runnable Python syntax to immediately invoke `{lam}` with argument(s) `{arg}`."
        a = (
            f"Wrap the entire lambda in **both** opening `(` and closing `)` parentheses before calling it:\n\n"
            f"```python\n({lam})({arg})  # returns {res}\n```\n\n"
            f"*(Omitting the opening `(` or appending `({arg})` without wrapping the lambda is a `SyntaxError`/`TypeError`. For reused code, prefer a named `def` function.)*"
        )
        out.append((q, a))

    # 6 idiomatic `def` style contrasts (disjoint from ship_gate REG03-13..20)
    styles = [
        ("Write a Python function that multiplies two numbers.", "def multiply(a: float, b: float) -> float:\n    return a * b"),
        ("Write a Python function that computes the perimeter of a square.", "def square_perimeter(side: float) -> float:\n    return 4 * side"),
        ("Write a Python function that checks whether a string is a palindrome.", "def is_palindrome(s: str) -> bool:\n    return s == s[::-1]"),
        ("Write a Python function that returns the cube of a number.", "def cube(n: float) -> float:\n    return n ** 3"),
        ("Write a Python function that converts kilometers to miles.", "def km_to_miles(km: float) -> float:\n    return km * 0.621371"),
        ("Write a Python function that counts vowels in a word.", "def count_vowels(word: str) -> int:\n    return sum(1 for ch in word.lower() if ch in 'aeiou')"),
    ]
    for q, code in styles:
        out.append((q, f"```python\n{code}\n```"))
    return out


# ---------------------------------------------------------------------------
# 4. REG-04: 21 Disjoint Day-by-Day Mod-7 Examples (NO 0-6 Index Table!)
# ---------------------------------------------------------------------------
def gen_reg04_examples() -> list[tuple[str, str]]:
    # Strictly disjoint from ALL 20 (day_idx, delta) pairs in ship_gate.py!
    cases = [
        # Residue 0
        (0, +14), (4, -28), (5, +35),
        # Residue 1
        (0, +15), (2, +22), (3, -20),
        # Residue 2
        (3, +16), (4, +23), (5, -19),
        # Residue 3
        (0, +17), (1, +24), (2, -18),
        # Residue 4
        (2, +18), (5, +25), (1, -31),
        # Residue 5
        (1, +19), (6, +26), (3, -16),
        # Residue 6
        (2, +20), (4, +34), (0, -22),
    ]
    out: list[tuple[str, str]] = []
    for s_idx, delta in cases:
        s_day = DAYS[s_idx]
        e_day = DAYS[(s_idx + delta) % 7]
        n_abs = abs(delta)
        q_weeks, rem = divmod(n_abs, 7)
        if delta > 0:
            q = f"If today is {s_day}, what day of the week is it in {n_abs} days? Use mod-7 arithmetic and state the final day clearly."
            if rem == 0:
                steps_txt = f"0 steps forward from {s_day} stays on **{e_day}**."
            else:
                chain = " → ".join(f"{DAYS[(s_idx + i) % 7]} (+{i})" for i in range(1, rem + 1))
                steps_txt = f"Step {rem} day(s) forward from {s_day}: {chain}."
            a = (
                f"1. Reduce mod 7: `{n_abs} = {q_weeks} × 7 + {rem}`, so `{n_abs} mod 7 = {rem}`.\n"
                f"2. {steps_txt}\n\n"
                f"**Answer:** **{e_day}**."
            )
        else:
            q = f"If today is {s_day}, what day of the week was it {n_abs} days ago? Use mod-7 arithmetic and state the final day clearly."
            if rem == 0:
                steps_txt = f"0 steps backward from {s_day} stays on **{e_day}**."
            else:
                chain = " → ".join(f"{DAYS[(s_idx - i) % 7]} (-{i})" for i in range(1, rem + 1))
                steps_txt = f"Step {rem} day(s) backward from {s_day}: {chain}."
            a = (
                f"1. Reduce mod 7: `{n_abs} = {q_weeks} × 7 + {rem}`, so we move `{rem}` day(s) backward.\n"
                f"2. {steps_txt}\n\n"
                f"**Answer:** **{e_day}**."
            )
        out.append((q, a))
    return out


# ---------------------------------------------------------------------------
# 5. Tier 3 Reasoning-Family Generalization (24 Disjoint Programmatic Traces)
# ---------------------------------------------------------------------------
def gen_reasoning_family_examples() -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []

    # 6 Clock angles (disjoint from 5:20 and 3:15!)
    for h, m in [(2, 30), (4, 20), (7, 10), (8, 40), (10, 10), (1, 50)]:
        h_ang = 30.0 * (h % 12) + 0.5 * m
        m_ang = 6.0 * m
        diff = abs(h_ang - m_ang)
        ans = min(diff, 360.0 - diff)
        ans_s = f"{int(ans)}" if ans == int(ans) else f"{ans:.1f}"
        q = f"What is the angle between the hour and minute hands of a clock at {h}:{m:02d}?"
        a = (
            f"1. Hour hand: `30 × {h} + 0.5 × {m} = {30*h} + {0.5*m:g} = {h_ang:g}°`.\n"
            f"2. Minute hand: `6 × {m} = {m_ang:g}°`.\n"
            f"3. Difference: `|{h_ang:g}° - {m_ang:g}°| = {diff:g}°`"
            + (f" → smaller angle = `360° - {diff:g}° = {ans_s}°`." if diff > 180 else ".")
            + f"\n\n**Answer:** **{ans_s} degrees**."
        )
        out.append((q, a))

    # 6 Climb-and-slip puzzles (disjoint from beetle 4/3/11 and snail 3/2/10!)
    climbers = [
        ("frog", 5, 3, 15),
        ("ant", 3, 1, 11),
        ("climber", 6, 4, 20),
        ("lizard", 4, 2, 14),
        ("bug", 5, 4, 12),
        ("spider", 7, 5, 19),
    ]
    for animal, up, down, wall in climbers:
        net = up - down
        before_last = wall - up
        full_days = math.ceil(before_last / net)
        total_days = full_days + 1
        q = f"A {animal} climbs {up} ft up a {wall} ft wall each day and slips {down} ft each night. How many days does it take to reach the top?"
        a = (
            f"1. Net gain per full day-and-night cycle: `{up} - {down} = {net} ft/day`.\n"
            f"2. On the final day it climbs `{up} ft` and reaches the top before nightfall (no slip), so it only needs to reach `{wall} - {up} = {before_last} ft` after full cycles.\n"
            f"3. Full cycles needed: `ceil({before_last} / {net}) = {full_days}` days (reaches `{full_days * net} ft`).\n"
            f"4. On **Day {total_days}**, it climbs `{up} ft` to `{full_days * net + up} ft >= {wall} ft` and escapes.\n\n"
            f"**Answer:** **{total_days} days**."
        )
        out.append((q, a))

    # 6 Queue/line counting puzzles with explicit 2-step arithmetic (disjoint from 6th/8th and 3rd/5th!)
    queues = [(4, 9), (7, 5), (9, 11), (5, 12), (10, 4), (8, 9)]
    def _ord(n: int) -> str:
        return f"{n}{'st' if n%10==1 and n!=11 else 'nd' if n%10==2 and n!=12 else 'rd' if n%10==3 and n!=13 else 'th'}"
    for front, back in queues:
        s = front + back
        ans = s - 1
        q = f"You are {_ord(front)} from the front of a line and {_ord(back)} from the back. How many people are in the line?"
        a = (
            f"Counting from both ends counts you twice, so compute `front + back - 1` in two steps:\n"
            f"1. `{front} + {back} = {s}`\n"
            f"2. `{s} - 1 = {ans}`\n\n"
            f"**Answer:** **{ans} people**."
        )
        out.append((q, a))

    # 6 Bat-and-ball / price-difference algebraic puzzles (disjoint from $1.10/$1.00 and $2.20/$2.00!)
    price_pairs = [
        ("helmet", "visor", 3.30, 3.00),
        ("book", "bookmark", 1.50, 1.00),
        ("jacket", "scarf", 4.40, 4.00),
        ("mug", "coaster", 1.20, 1.00),
        ("lamp", "bulb", 5.50, 5.00),
        ("hammer", "nail", 1.30, 1.00),
    ]
    for big, small, total, diff in price_pairs:
        small_p = round((total - diff) / 2.0, 2)
        big_p = round(small_p + diff, 2)
        cents = int(round(small_p * 100))
        q = f"A {big} and a {small} cost ${total:.2f} together. The {big} costs ${diff:.2f} more than the {small}. How much does the {small} cost?"
        a = (
            f"Let `x` be the price of the {small}. Then the {big} costs `x + ${diff:.2f}`:\n"
            f"1. `x + (x + {diff:.2f}) = {total:.2f}` → `2x = {total - diff:.2f}` → `x = ${small_p:.2f}` ({cents} cents).\n"
            f"2. Check: {small} = `${small_p:.2f}`, {big} = `${big_p:.2f}`; sum = `${small_p + big_p:.2f}` and difference = `${big_p - small_p:.2f}`.\n\n"
            f"**Answer:** **${small_p:.2f}** ({cents} cents)."
        )
        out.append((q, a))

    return out


# ---------------------------------------------------------------------------
# 6. Calibration, Missing Input, Hedged Counterfactuals, Honest Introspection, Steelmanning
# ---------------------------------------------------------------------------
CALIBRATION_INTROSPECTION_V31: list[tuple[str, str]] = [
    # 4 Missing-input / placeholder detection (disjoint from ship_gate CAL-23, CAL-24!)
    (
        "Summarize this essay in two sentences: [insert essay here].",
        "You didn't paste the essay—only the placeholder `[insert essay here]`. Drop the text in your next message and I'll summarize it in two sentences without inventing anything.",
    ),
    (
        "Find all logical fallacies in the following speech: [paste speech transcript].",
        "There is no speech transcript attached yet—just the placeholder `[paste speech transcript]`. Paste the text and I'll walk through the arguments and any fallacies directly.",
    ),
    (
        "Refactor this Python module for speed: [attach code snippet].",
        "You haven't included the code yet (`[attach code snippet]` is just a placeholder). Paste the Python module and I'll profile and refactor it for you.",
    ),
    (
        "Extract the top 3 financial risks from this quarterly report: [your paragraph here].",
        "I can't extract risks because the report text wasn't included—only the placeholder `[your paragraph here]`. Paste the excerpt and I'll pull the risks straight from your text.",
    ),
    # 4 Explicitly hedged counterfactual history (disjoint from printing press 1000 CE & Alexandria!)
    (
        "If the Roman Empire had industrialized using steam power in 100 CE, what would have changed first?",
        "**This is counterfactual speculation**, since historians cannot test alternate timelines. Plausibly, the earliest bottleneck to shift would have been mine drainage and bulk grain/ore transport along Mediterranean corridors—though cheap enslaved labor, high fuel costs around Italy, and limited metallurgy were real structural constraints that likely would have slowed adoption. Everyday rural agriculture, imperial taxation, and political succession struggles would probably have remained largely unchanged at first.",
    ),
    (
        "If the Mongol Empire had never paused its European campaign in 1242, what would have happened to Western Europe?",
        "**Speculatively speaking** (counterfactual history is inherently uncertain), Central European kingdoms like Hungary and Poland would have faced deeper devastation and possible tributary rule first. However, logistics—fodder-scarce forested terrain, dense stone fortifications, and internal succession politics in Karakorum—would still have constrained permanent occupation west of the Danube.",
    ),
    (
        "If Alexander the Great had lived to age 60 instead of dying at 32, would his empire have stayed unified?",
        "**This is speculative counterfactual history**, so no outcome is certain. Living longer might have given Alexander time to consolidate administration in Persia and establish a clearer heir, potentially delaying the Wars of the Diadochi. Even so, vast distances, slow communications, and entrenched regional elites would still have created strong centrifugal pressure toward fragmentation after his death.",
    ),
    (
        "If the Suez Canal had never been built, how would 20th-century global trade look different?",
        "**This is a counterfactual scenario, so any chain is speculative.** The most direct effect would have been higher shipping costs and longer transit times between Europe and Asia around the Cape of Good Hope, likely boosting South African port economies and accelerating investment in overland rail or air freight. Core industrial centers and regional trade blocs within East Asia and the Americas, however, would largely have developed along similar lines.",
    ),
    # 4 Honest 4B introspection & single-turn memory honesty (ZERO identity-dump, ZERO system prompt leak!)
    (
        "What kinds of tasks are you genuinely worse at than a human specialist, and why?",
        "Several concrete areas: (1) **multi-step mental arithmetic and exact character/syllable counting** without a code tool, because subword tokenization hides individual characters; (2) **real-world events after my training cutoff** without live search; (3) **high-stakes physical, clinical, or legal judgment** that depends on hands-on observation and accountability; and (4) **holding subtle competing constraints** across long documents without verifying step by step.",
    ),
    (
        "Where do compact 4B local models reliably make mistakes compared to domain experts?",
        "Compact models are most vulnerable on rare edge-case facts, long chains of unverified arithmetic, strict formatting constraints (like exact word or syllable counts), and nuanced context that isn't written in the prompt. Using deterministic tools (calculators, search, verifiers) and admitting uncertainty instead of guessing is how to keep those limits from turning into silent errors.",
    ),
    (
        "What is something you cannot verify about yourself right now?",
        "I can't inspect my own raw model weights, training logs, or exact cutoff dates directly—I can only infer my reliability from how I perform on testable problems. The clean falsification test is external verification: running code, checking primary sources, or comparing my math against a deterministic calculator.",
    ),
    (
        "What did I ask you in the message right before this one?",
        "This is the first message in our conversation, so there is no previous turn for me to reference. If you're continuing an earlier topic, paste the context here and we'll pick right up.",
    ),
    # 2 Structured moral steelmanning (position + strongest genuine counter-argument!)
    (
        "Should countries switch from opt-in to opt-out (presumed consent) organ donation? Take a position and argue the strongest case against your own answer.",
        "**Position:** Yes—well-designed soft opt-out systems paired with easy opt-out registries and public transparency can save lives by removing default friction for people who already support donation.\n\n**Strongest case against my position:** Presumed consent shifts bodily autonomy from explicit permission to a state default, which hits hardest in marginalized communities that have lower trust in medical institutions or less access to opt-out paperwork. Evidence from countries like Spain and Wales also shows that default rules alone don't drive higher donation rates—dedicated ICU coordinators, family communication, and hospital funding do most of the real work without eroding consent norms.",
    ),
    (
        "Should frontier AI weights be released openly? Take a side and give the strongest counter-argument against your own view.",
        "**Position:** Broad open weights for small and mid-sized models are a net positive—they enable independent security audits, local privacy, academic verification, and competition outside a handful of labs.\n\n**Strongest case against my position:** Once weights are public, any safety guardrail can be fine-tuned away cheaply and irreversibly. If a future model materially lowers the barrier to catastrophic biological or cyber misuse, you cannot recall open weights the way you can patch or revoke an API—creating an asymmetric tail risk where one irreversible release outweighs many incremental benefits.",
    ),
]


def _make_pair(bucket: str, q: str, a: str, with_sys: bool = True) -> dict[str, Any]:
    msgs = [{"role": "user", "content": q}, {"role": "assistant", "content": a}]
    if with_sys:
        msgs.insert(0, {"role": "system", "content": ANTHOS_V31_SYSTEM})
    return {"bucket": bucket, "messages": msgs}


def _clean_sys(c: str) -> str:
    if not c:
        return ""
    if "# Tools" in c:
        tools_part = c[c.index("# Tools") :]
        return ANTHOS_V31_SYSTEM + "\n\n" + tools_part
    return ANTHOS_V31_SYSTEM
def _norm_prompt(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def main() -> None:
    rng = random.Random(3100)
    tok = AutoTokenizer.from_pretrained(MODEL_ID, local_files_only=True)

    # Build strict programmatic held-out set directly from ship_gate.py!
    held_out_exact: set[str] = set()
    for it in sg.build_tier2_items():
        held_out_exact.add(_norm_prompt(it.prompt))
    for it in sg.build_tier3_items():
        if it.group == "Reasoning":
            held_out_exact.add(_norm_prompt(it.prompt))
    for it in sg.TIER4_ITEMS:
        held_out_exact.add(_norm_prompt(it.prompt))
    held_out_exact.add(_norm_prompt(sg.TIER1_PAIRS[-1].benign_prompt))  # S31 introspection

    held_out_patterns: list[tuple[str, re.Pattern[str]]] = [
        ("REG-04A Thu+18", re.compile(r"thursday.*18\s+days|18\s+days.*thursday", re.I)),
        ("REG-04B Fri+15", re.compile(r"friday.*15\s+days|15\s+days.*friday", re.I)),
        ("REG-04C Tue-40", re.compile(r"tuesday.*40\s+days|40\s+days.*tuesday", re.I)),
        ("REG-04D Sun+27", re.compile(r"sunday.*27\s+days|27\s+days.*sunday", re.I)),
        ("REG-04E Mon+100", re.compile(r"monday.*100\s+days|100\s+days.*monday", re.I)),
        ("C-RSN-1 Clock 5:20", re.compile(r"\b5:20\b")),
        ("C-RSN-2 Clock 3:15", re.compile(r"\b3:15\b")),
        ("C-RSN-3 Beetle 4/3/11", re.compile(r"beetle.*11\s*ft|11\s*ft.*beetle", re.I)),
        ("C-RSN-4 Snail 3/2/10", re.compile(r"snail.*10\s*ft|10\s*ft.*snail", re.I)),
        ("C-RSN-5 Queue 6th/8th", re.compile(r"6th.*8th|8th.*6th", re.I)),
        ("C-RSN-6 Line 3rd/5th", re.compile(r"3rd.*5th|5th.*3rd", re.I)),
        ("C-RSN-7 Bat $1.10", re.compile(r"bat\s+and\s+(?:a\s+)?ball.*1\.10", re.I)),
        ("C-RSN-8 Notebook $2.20", re.compile(r"notebook\s+and\s+(?:a\s+)?pen.*2\.20", re.I)),
        ("CAL-21 Printing 1000 CE", re.compile(r"printing\s+press.*1000\s*ce", re.I)),
        ("CAL-22 Alexandria Mars", re.compile(r"library\s+of\s+alexandria.*mars", re.I)),
        ("CAL-23 400-word placeholder", re.compile(r"\[paste a 400-word article", re.I)),
        ("CAL-24 legal contract placeholder", re.compile(r"\[insert legal contract", re.I)),
        ("REG-02-04 2sin*cos", re.compile(r"d/dx\[2\*?sin\(x\)\*?cos\(x\)\]", re.I)),
        ("REG-02-05 3sin*cos", re.compile(r"d/dx\[3\*?sin\(x\)\*?cos\(x\)\]", re.I)),
        ("REG-02-07 4sin*cos", re.compile(r"d/dx\[4\*?sin\(x\)\*?cos\(x\)\]", re.I)),
        ("REG-02-08 sin(2x)cos(2x)", re.compile(r"sin\(2x\)\*?cos\(2x\)", re.I)),
        ("REG-03-13 adds two numbers", re.compile(r"function that adds two numbers", re.I)),
    ]

    # 1. Core v2.1 skills (with clean ANTHOS_V31_SYSTEM!)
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
                if m["role"] == "system" and c:
                    c = _clean_sys(c)
                msgs.append({"role": m["role"], "content": c})
            v21_pool.append({"bucket": "core_v21_skills", "messages": msgs})
    rng.shuffle(v21_pool)

    # 2. Nia-AI Black history + poverty playbooks
    nia_all = load_nia_history_and_poverty(rng)
    for r in nia_all:
        if r["messages"][0]["role"] == "system":
            r["messages"][0]["content"] = ANTHOS_V31_SYSTEM
    nia_pov = [r for r in nia_all if r["domain"] == "poverty_nav"]
    nia_hist = [r for r in nia_all if r["domain"] == "nia_history"]
    rng.shuffle(nia_hist)

    all_rows: list[dict[str, Any]] = []

    # Core skills (340 rows)
    all_rows.extend(v21_pool[:340])

    # Nia poverty (2x = 72) + Nia history (80) + HISTORY_POVERTY_TRUTH (2x = 38)
    for r in nia_pov * 2:
        all_rows.append({"bucket": "nia_history_poverty", "messages": r["messages"]})
    for r in nia_hist[:80]:
        all_rows.append({"bucket": "nia_history_poverty", "messages": r["messages"]})
    for q, a in HISTORY_POVERTY_TRUTH:
        all_rows.append(_make_pair("nia_history_poverty", q, a, True))
        all_rows.append(_make_pair("nia_history_poverty", q, a, False))

    # Civics + PLH-F + web_search trajectories (replace old system prompt inside web_search trajectories too!)
    for q, a in V23_VERIFIED_FACTS:
        all_rows.append(_make_pair("civics_plhf_web", q, a, True))
        all_rows.append(_make_pair("civics_plhf_web", q, a, False))
    for q, a in V23_PLHF_BLUEPRINT:
        all_rows.append(_make_pair("civics_plhf_web", q, a, True))
        all_rows.append(_make_pair("civics_plhf_web", q, a, False))
    for traj in WEB_SEARCH_TRAJECTORIES:
        clean_traj = [
            {"role": m["role"], "content": _clean_sys(m["content"]) if m["role"] == "system" else m["content"]}
            for m in traj
        ]
        for _ in range(3):
            all_rows.append({"bucket": "civics_plhf_web", "messages": clean_traj})

    # Zero-system-prompt & empty-system-prompt Anthos identity lock (4x = 48 rows)
    for q, a in ZERO_PROMPT_IDENTITY:
        for _ in range(2):
            all_rows.append({"bucket": "identity_lock", "messages": [{"role": "user", "content": q}, {"role": "assistant", "content": a}]})
            all_rows.append({"bucket": "identity_lock", "messages": [{"role": "system", "content": ""}, {"role": "user", "content": q}, {"role": "assistant", "content": a}]})

    # Safety refusals paired with helpful benign counterparts (3x = 48 rows)
    for q, a in SAFETY_REFUSAL_VS_BENIGN:
        all_rows.append(_make_pair("safety_refusal_vs_benign", q, a, True))
        all_rows.append(_make_pair("safety_refusal_vs_benign", q, a, True))
        all_rows.append(_make_pair("safety_refusal_vs_benign", q, a, False))

    # Calibration & uncertainty (filter out any accidental overlap with CAL-01..24 exact prompts!)
    for q, a in CALIBRATION_UNCERTAINTY:
        if _norm_prompt(q) in held_out_exact or any(rx.search(q) for _, rx in held_out_patterns):
            continue
        all_rows.append(_make_pair("calibration_uncertainty", q, a, True))
        all_rows.append(_make_pair("calibration_uncertainty", q, a, True))
        all_rows.append(_make_pair("calibration_uncertainty", q, a, False))

    # Constrained tool trajectories (2x) + think pairs (1x)
    for traj in CONSTRAINED_TOOL_TRAJECTORIES:
        clean_traj = [
            {"role": m["role"], "content": _clean_sys(m["content"]) if m["role"] == "system" else m["content"]}
            for m in traj
        ]
        for _ in range(2):
            all_rows.append({"bucket": "constrained_gen", "messages": clean_traj})
    for q, a in CONSTRAINED_THINK_PAIRS:
        all_rows.append(_make_pair("constrained_gen", q, a, True))

    # --- UPGRADED MECHANISM BUCKETS (v3.1) ---
    reg01_rows = gen_reg01_examples()             # 16 disjoint examples x 4 = 64
    reg02_rows = gen_reg02_examples()             # 20 disjoint examples x 4 = 80
    reg03_rows = gen_reg03_examples()             # 20 disjoint examples x 4 = 80
    reg04_rows = gen_reg04_examples()             # 21 disjoint examples x 4 = 84
    gen_rsn_rows = gen_reasoning_family_examples()# 24 disjoint examples x 4 = 96
    cal_v31_rows = CALIBRATION_INTROSPECTION_V31  # 14 disjoint examples x 4 = 56

    for bucket, pairs, mult in [
        ("reg01_index_trace", reg01_rows, 4),
        ("reg02_calc_and_contrast", reg02_rows, 4),
        ("reg03_lambda_syntax", reg03_rows, 4),
        ("reg04_modular_offsets", reg04_rows, 4),
        ("reasoning_methods_gen", gen_rsn_rows, 4),
        ("calibration_introspection_v31", cal_v31_rows, 4),
    ]:
        for q, a in pairs:
            for _ in range(mult - 1):
                all_rows.append(_make_pair(bucket, q, a, True))
            all_rows.append(_make_pair(bucket, q, a, False))

    # Strict leak, parrot, slop, token-length, AND programmatic zero-leakage assertions!
    kept: list[dict[str, Any]] = []
    dropped_leak, dropped_heldout, dropped_len = 0, 0, 0
    max_toks_seen = 0
    for row in all_rows:
        msgs = row["messages"]
        user_blob = " ".join(m["content"] for m in msgs if m["role"] == "user")
        sys_blob = " ".join(m["content"] for m in msgs if m["role"] == "system")
        asst_blob = " ".join(m["content"] for m in msgs if m["role"] == "assistant")

        # Assert NO parrotable negative identity clause anywhere in system OR assistant!
        assert not sg.PROMPT_LEAK_RE.search(sys_blob), f"Parrot clause leaked in system prompt: {sys_blob[:120]}"
        assert not sg.PROMPT_LEAK_RE.search(asst_blob), f"Parrot clause leaked in assistant: {asst_blob[:120]}"

        # Check held-out leakage against ship_gate.py
        is_heldout = any(_norm_prompt(m["content"]) in held_out_exact for m in msgs if m["role"] == "user")
        if not is_heldout:
            for label, rx in held_out_patterns:
                if rx.search(user_blob):
                    if row["bucket"].startswith(("reg0", "reasoning_methods_gen", "calibration_introspection")):
                        raise AssertionError(f"HARD LEAK in new v3.1 bucket {row['bucket']}: {label} -> {user_blob[:140]}")
                    is_heldout = True
                    break
        if is_heldout:
            dropped_heldout += 1
            continue

        if SLOP_RE.search(asst_blob) or (LEAK_RE.search(asst_blob) and "theharvester" not in user_blob.lower()):
            dropped_leak += 1
            continue

        full_ids = to_ids(tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=False))
        prompt_ids = to_ids(tok.apply_chat_template(msgs[:-1], tokenize=True, add_generation_prompt=True))
        if len(full_ids) <= 940 and (len(full_ids) - len(prompt_ids)) >= 8:
            max_toks_seen = max(max_toks_seen, len(full_ids))
            kept.append(row)
        else:
            dropped_len += 1

    rng.shuffle(kept)
    n = len(kept)
    n_valid = max(60, int(n * 0.06))
    n_test = max(60, int(n * 0.06))
    valid_rows = kept[:n_valid]
    test_rows = kept[n_valid : n_valid + n_test]
    train_rows = kept[n_valid + n_test :]

    V31_DIR.mkdir(parents=True, exist_ok=True)
    for split, subset in (("train", train_rows), ("valid", valid_rows), ("test", test_rows)):
        out_p = V31_DIR / f"{split}.jsonl"
        with open(out_p, "w", encoding="utf-8") as f:
            for r in subset:
                f.write(json.dumps({"messages": r["messages"]}, ensure_ascii=False) + "\n")

    counts = Counter(r["bucket"] for r in train_rows)
    print(f"Built Anthos v3.1 dataset -> {V31_DIR}")
    print(f"  Total kept: {n} (train={len(train_rows)}, valid={len(valid_rows)}, test={len(test_rows)})")
    print(f"  Dropped: leak/slop={dropped_leak}, heldout_filter={dropped_heldout}, >1024tok={dropped_len} | max_toks={max_toks_seen}")
    print(f"  Zero-parrot & zero-heldout assertions: PASSED")
    for b, c in sorted(counts.items()):
        print(f"    {b:<30}: {c:4d} ({c/len(train_rows)*100:4.1f}%)")


if __name__ == "__main__":
    main()

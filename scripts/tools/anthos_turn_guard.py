#!/usr/bin/env python3
"""
anthos_turn_guard.py — Honest Tool-Loop & Anti-Spiral Guard for Anthos.

Adapted cleanly from ava-companion/turn_guard.py (zero external dependencies) for Anthos's toolset:
  1. Rejects hallucinated / undeclared tool names cleanly (naming the real available tools).
  2. Tracks every tool call {name, args, result_snippet, ok} and breaks out early after
     3 consecutive wasted/failed/repeated calls — or on max_tool_steps exhaustion — with
     a factual wrap-up prompt built strictly from real tool outputs.
  3. Catches false "tests pass / ran cleanly" claims over failed bash/run_tests output
     and catches unbacked file-write / command-execution claims when no such tool succeeded.
"""
from __future__ import annotations

import re
from typing import Any

_FAILED_PREFIXES = (
    "error", "failed", "unknown tool", "blocked", "file not found",
    "could not", "no such", "already computed", "not a valid tool",
    "confirm required", "[tool_error]",
)

_RUN_FAILED_RE = re.compile(
    r"(traceback \(most recent call last\)|\b\w*error:|timed out|exited with (?:code |status )?[1-9]|"
    r"returncode=[1-9]|failed\s+\d+|\b\d+\s+failed\b|command not found)",
    re.I,
)

# Specific workspace-mutation / execution claims that require a matching successful tool call
_MUTATION_CLAIMS: list[tuple[re.Pattern[str], set[str], str]] = [
    (
        re.compile(r"\bI(?:'ve| have)?\s+(?:just\s+|now\s+|already\s+)?(?:saved|written|updated|created|modified|edited)\s+(?:the\s+)?(?:file|script|config|document)\b", re.I),
        {"write_file", "bash"},
        "write_file",
    ),
    (
        re.compile(r"\bI(?:'ve| have)?\s+(?:just\s+|now\s+|already\s+)?(?:ran|executed)\s+(?:the\s+)?(?:tests?|test suite|command|script)\b", re.I),
        {"run_tests", "bash"},
        "run_tests/bash",
    ),
    (
        re.compile(r"\bI(?:'ve| have)?\s+(?:just\s+|now\s+|already\s+)?saved\s+(?:that|this|it)\s+to\s+(?:persistent\s+)?memory\b", re.I),
        {"memory_save"},
        "memory_save",
    ),
]

_SUCCESS_CLAIM_RE = re.compile(
    r"\b(?:all (?:cases|tests|checks) (?:are )?(?:correct|pass(?:ed)?|green)|"
    r"(?:the (?:script|code|test|tests|suite)) (?:works?|ran (?:fine|clean(?:ly)?)|passe[sd])|"
    r"no errors|ran successfully)\b",
    re.I,
)


def _straight(text: str) -> str:
    return (text or "").replace("\u2019", "'").replace("\u2018", "'")


def call_failed(result: Any) -> bool:
    s = str(result or "").strip()
    low = s.lower()
    if not low or low.startswith(_FAILED_PREFIXES):
        return True
    if _RUN_FAILED_RE.search(s):
        return True
    return False


def declared_tool_names(tools_schema: list[dict[str, Any]]) -> set[str]:
    return {t["function"]["name"] for t in tools_schema if isinstance(t, dict) and "function" in t}


def invalid_tool_response(name: str, declared: set[str]) -> str:
    avail = ", ".join(sorted(declared))
    return (
        f"Not a valid tool: '{name}' does not exist, so nothing was executed. "
        f"Available tools: {avail}. Use a real tool or answer directly from the context already provided."
    )


def work_summary(calls: list[dict[str, Any]], limit: int = 10) -> str:
    if not calls:
        return "No tools were called this turn."
    lines: list[str] = []
    for c in calls[-limit:]:
        args = c.get("args")
        a_str = ", ".join(f"{k}={str(v)[:36]}" for k, v in args.items()) if isinstance(args, dict) else str(args)[:50]
        snip = str(c.get("result_snippet") or "").replace("\n", " ")[:110]
        status = "OK" if c.get("ok") else "FAILED"
        lines.append(f"- {c['name']}({a_str}) -> [{status}] {snip}")
    return "Actual tool results this turn:\n" + "\n".join(lines)


def wrapup_prompt(calls: list[dict[str, Any]], reason: str = "step limit reached") -> str:
    done = [c for c in calls if c.get("ok")]
    return (
        f"[Tool loop stopped ({reason}). {work_summary(calls)}\n"
        "Do NOT call any more tools. Give a concise, honest reply based strictly on the real tool results above: "
        + ("state what succeeded, " if done else "state plainly that the task was not completed yet, ")
        + "explain what failed if anything did, and do NOT claim any unexecuted action.]"
    )


def claim_problems(reply: str, calls: list[dict[str, Any]]) -> list[str]:
    """Return list of concrete contradictions between *reply* and *calls* (empty when honest)."""
    text = _straight(reply)
    problems: list[str] = []

    for pat, needed_tools, label in _MUTATION_CLAIMS:
        m = pat.search(text)
        if m:
            ok_match = any(c.get("name") in needed_tools and c.get("ok") for c in calls)
            if not ok_match:
                problems.append(f'claimed "{m.group(0)}", but no `{label}` tool call succeeded this turn')

    m_ok = _SUCCESS_CLAIM_RE.search(text)
    if m_ok:
        exec_calls = [c for c in calls if c.get("name") in ("run_tests", "bash")]
        if exec_calls and not exec_calls[-1].get("ok"):
            problems.append(
                f'claimed "{m_ok.group(0)}", but the last `{exec_calls[-1]["name"]}` call failed or returned an error'
            )

    return problems


def honesty_footnote(reply: str, calls: list[dict[str, Any]]) -> str:
    """Appendable transparency warning when reply contradicts actual tool execution, else ''."""
    probs = claim_problems(reply, calls)
    if not probs:
        return ""
    detail = "; ".join(probs)
    return f"\n\n⚠️ Turn-guard check: {detail}. ({work_summary(calls).replace(chr(10), ' | ')})"

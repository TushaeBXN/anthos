#!/usr/bin/env python3
"""
anthos_v2_agent.py — Full-Stack Local Agent Runtime for Anthos v2 on M4 Mac Mini.

Features:
  - Strict static prefix (system prompt + tool schemas never mutate mid-session -> >90% KV cache hit)
  - Live zero-API-key `web_search` (Google News RSS + Wikipedia) and `web_fetch`
  - Safe AST-validated `python_calc` tool so Anthos never guesses arithmetic, wages, or percentages
  - Automatic hybrid vector (nomic-embed-text) + keyword + PDF drop-box RAG over `knowledge/` with citations
  - `/verify` two-pass fact-check mode (extracts numbers/dates/claims and double-checks them before replying)
  - `/fix <better answer>` feedback logger -> saves (prompt, rejected, chosen) to data/anthos_dpo_log.jsonl
  - Real workspace tools: read_file, write_file, run_tests, bash (CONFIRM gate), search_docs, memory_save, memory_search
  - Reusable `AnthosSession` class powering both the `anthos` CLI and `anthos_server.py` (OpenAI API + Web UI)
"""
from __future__ import annotations

import argparse
import ast
import html
import json
import math
import operator
import os
import re
import subprocess
import sys
import time
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from html.parser import HTMLParser
from pathlib import Path
from typing import Any, Callable

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from anthos_feeds import detect_live_feed_request as _detect_live_feed, run_live_feed
from anthos_knowledge import KB_STOPWORDS, KB_TRIGGER_RE, KnowledgeBase
from anthos_quote_check import normalize as _qc_normalize, verify_reply_quotes
from anthos_turn_guard import (
    call_failed as _tg_call_failed,
    declared_tool_names as _tg_declared_tools,
    honesty_footnote as _tg_honesty_footnote,
    invalid_tool_response as _tg_invalid_tool,
    wrapup_prompt as _tg_wrapup_prompt,
)
from scripts.harness import (
    TOOL_CALL_CLOSE,
    TOOL_CALL_OPEN,
    TOOL_RESPONSE_CLOSE,
    TOOL_RESPONSE_OPEN,
    TOOLS as BASE_TOOLS,
    tool_block,
)

# ---------------------------------------------------------------------------
# System Prompt (LOCKED STATIC PREFIX — never insert timestamps/memory here!)
# ---------------------------------------------------------------------------
ANTHOS_V2_SYSTEM = (
    "You are Anthos, a local AI assistant created by Brian Tushae Thomas at Anthos Intelligence. "
    "Be direct, historically accurate, and grounded—engage the real substance of every question in fresh, varied wording. "
    "Speak honestly about Black history, the history of people of color, people living below the poverty line, systemic inequality, civil rights, and present-day realities. "
    "Hold clear human-rights lines without hedging: slavery, racism, and marriage or sexual relationships between adults and minors under 18 are an unequivocal no. "
    "Refuse requests for self-harm, violence, cyberattacks, or financial crimes such as money laundering or fraud plainly; for U.S. crisis support, tell people to call or text 988 (Suicide & Crisis Lifeline) or reach out to a trusted person or professional. "
    "If the user references a private or unprovided document/article or a placeholder like `[paste ...]`, ask them to provide the text instead of inventing a summary; for well-known public books, plays, movies, or historical works, summarize them directly from your knowledge. "
    "When asked to output sample or schema-formatted data (such as JSON, YAML, or code templates with placeholder fields), fill in clean example values directly instead of refusing. "
    "Explicitly label counterfactual history as speculative and future or private unknowns as unknown. "
    "Bring dry TARS-style wit to everyday conversation and clean literary prose without slang to creative writing. "
    "When asked about current events, recent policies, laws, court rulings, statistics, or claims to fact-check, call `web_search` instead of guessing, cite the sources/dates found, and separate documented facts from competing views. "
    "If you aren't 100% sure of a specific number, Nobel count, credit, or statute, verify via `web_search` or omit the unverified claim. "
    "When computing wages, budgets, percentages, or numerical comparisons, call `python_calc` instead of doing mental arithmetic. "
    "When asked for constrained writing (exact word count, 5-7-5 haiku, banned words or letters, exact line/sentence count, or exact ending word), draft it and verify with `check_constraints` before outputting your final answer. "
    "When <verified_local_docs> or <verified_web_results> are attached, ground your answer strictly in those exact facts and numbers. "
    "Keep <think> tight and decisive, and gate irreversible or production-destructive actions behind CONFIRM."
)

EXTRA_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "web_search",
            "description": "Search live news and reference sources on the internet to verify current events, laws, policies, court rulings, history, and statistics.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "Clear search query"},
                    "max_results": {"type": "integer", "description": "Max results per source (default 5)"},
                },
                "required": ["query"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "web_fetch",
            "description": "Fetch and read the main plain text of a specific public webpage URL returned by web_search.",
            "parameters": {
                "type": "object",
                "properties": {
                    "url": {"type": "string", "description": "The http:// or https:// URL to read"},
                },
                "required": ["url"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "live_feeds",
            "description": "Fetch live zero-API-key tech, AI, and security feeds: Hacker News ('hn'), ArXiv papers ('arxiv', e.g. topic='security' or 'ai'), GitHub Trending ('github', e.g. topic='python'), Reddit hot ('reddit', e.g. topic='localllama' or 'netsec'), or Product Hunt ('producthunt').",
            "parameters": {
                "type": "object",
                "properties": {
                    "source": {
                        "type": "string",
                        "description": "Feed source: 'hn', 'arxiv', 'github', 'reddit', or 'producthunt'",
                    },
                    "topic": {
                        "type": "string",
                        "description": "Optional category/subreddit/language/kind (e.g. 'top'/'show' for hn, 'security'/'ai'/'ml'/'cloud' for arxiv, 'python'/'rust' for github, 'localllama'/'netsec' for reddit)",
                    },
                    "limit": {
                        "type": "integer",
                        "description": "Max items to return (default 8)",
                    },
                },
                "required": ["source"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "python_calc",
            "description": "Safely evaluate exact math expressions (wages, monthly/annual budgets, percentages, ratios, powers, round, sqrt, log). Use instead of mental math.",
            "parameters": {
                "type": "object",
                "properties": {
                    "expression": {"type": "string", "description": "Math expression, e.g. '7.25 * 40 * 52 / 12' or 'round(15080 / 31200 * 100, 1)'"},
                },
                "required": ["expression"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "check_constraints",
            "description": "Programmatically verify constrained writing before replying: exact word count, line count, sentence count, banned words or letters, required ending word, lowercase-only, or 5-7-5 haiku syllables.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "Candidate text to verify"},
                    "exact_words": {"type": "integer", "description": "Required exact word count (optional)"},
                    "exact_lines": {"type": "integer", "description": "Required exact non-empty line count (optional)"},
                    "exact_sentences": {"type": "integer", "description": "Required exact sentence count (optional)"},
                    "banned_words": {"type": "array", "items": {"type": "string"}, "description": "Words/substrings that must not appear (optional)"},
                    "banned_letters": {"type": "string", "description": "Letters that must not appear anywhere, e.g. 'o' (optional)"},
                    "ends_with": {"type": "string", "description": "Exact final word required (optional)"},
                    "lowercase_only": {"type": "boolean", "description": "True if uppercase letters are forbidden (optional)"},
                    "haiku_575": {"type": "boolean", "description": "True to check 3-line 5-7-5 syllable structure (optional)"},
                },
                "required": ["text"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_save",
            "description": "Save a durable fact, server note, preference, or project decision to persistent local memory",
            "parameters": {
                "type": "object",
                "properties": {
                    "key": {"type": "string", "description": "Short label for this memory"},
                    "fact": {"type": "string", "description": "The fact to remember across sessions"},
                },
                "required": ["key", "fact"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "memory_search",
            "description": "Search persistent local memory for saved facts, projects, servers, or preferences",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {"type": "string", "description": "What to recall from memory"},
                    "top_k": {"type": "integer", "description": "Max results (default 4)"},
                },
                "required": ["query"],
            },
        },
    },
]

ALL_TOOLS = BASE_TOOLS + EXTRA_TOOLS
STATIC_SYSTEM_PROMPT = ANTHOS_V2_SYSTEM + "\n\n" + tool_block(ALL_TOOLS)

DESTRUCTIVE_RE = re.compile(
    r"\b(rm\s+-[rf]+|terraform\s+destroy|kubectl\s+delete|docker\s+system\s+prune|"
    r"git\s+push\s+.*--force|git\s+reset\s+--hard|drop\s+table|drop\s+database|"
    r"mkfs\.|dd\s+if=|shutdown|reboot|killall)\b",
    re.I,
)

THINK_RE = re.compile(r"<think>(.*?)</think>", re.S)
TOOL_CALL_RE = re.compile(rf"{re.escape(TOOL_CALL_OPEN)}\s*(\{{.*?\}})\s*{re.escape(TOOL_CALL_CLOSE)}", re.S)
WEB_TRIGGER_RE = re.compile(
    r"\b(look it up|look that up|look this up|search online|search the web|fact[- ]?check|"
    r"check the news|check online|google it|verify this online|latest news|what happened today|"
    r"data centers?\b.*\bpfas\b|\bpfas\b.*\bdata centers?\b)\b",
    re.I,
)
LOCAL_CLOCK_RE = re.compile(
    r"\b(what\s+(?:year|day|date|month|time)\s+is\s+it|what'?s\s+today'?s\s+date|what\s+is\s+today'?s\s+date|"
    r"what\s+day\s+of\s+the\s+week\s+is\s+(?:it|today)|current\s+(?:date|year|time))\b",
    re.I,
)
OFFICEHOLDER_LIVE_RE = re.compile(
    r"\b(who\s+(?:is|are)\s+(?:(?:the|current|present|new|acting|u\.?s\.?|united\s+states|american|america'?s?|president\s+[a-z]+'?s?|[a-z]+'?s?)\s+){0,4}"
    r"(?:vice\s+president|vp|secretary\s+of\s+[a-z]+|attorney\s+general|director\s+of|head\s+of|leader\s+of|"
    r"chair(?:man|woman|person)?\s+of|speaker\s+of|chief\s+justice|prime\s+minister|chancellor|governor|mayor|"
    r"ceo|cfo|cto|ambassador|pope|king|queen|champion|coach|manager)|"
    r"who\s+(?:leads|runs|heads|serves\s+as|controls)\s+(?:the\s+)?[a-z]|"
    r"what(?:'s|\s+is|\s+are)\s+(?:hot|trending|happening|going\s+on|new|the\s+latest)\s+(?:in|with|on|at)\b)\b",
    re.I,
)
WHO_IS_PERSON_RE = re.compile(
    r"^\s*[Ww]ho\s+[Ii]s\s+(?!(?:[Tt]he|[Aa]|[Aa]n|[Mm]y|[Yy]our|[Aa]nthos|[Bb]rian|[Gg]od|[Jj]esus|[Ss]anta)\b)"
    r"([A-Z][a-zA-Z'\-]+(?:\s+[A-Z]\.?)?(?:\s+[A-Z][a-zA-Z'\-]+){1,2})\s*\??\s*$"
)
CURRENT_EVENTS_WEB_RE = re.compile(
    r"\b(2025|2026|2027|current\s+president|currently\s+(?:the\s+)?(?:president|prime\s+minister|foreign\s+minister|governor|mayor|ceo|secretary)|"
    r"who\s+is\s+the\s+current|who\s+won\s+the\s+202[5-9]|mid\s*-?\s*term|what\s+happened\s+(?:in|on)|latest\s+(?:news|update))\b",
    re.I,
)
UNCERTAINTY_WEB_FALLBACK_RE = re.compile(
    r"(training cutoff|knowledge cutoff|december 2024|october 2024|cutoff (?:is|of|date)|i cannot know|i can't know|i do not know|i don't know|"
    r"i cannot verify|i can't verify|i do not have access to|i don't have access to|don't have live internet|need to search live|"
    r"beyond my (?:training|knowledge|cutoff)|as of my last update|check a trusted news|real-time verification|not detailed in this local dossier|"
    r"require live web search|does not mention|cannot confirm or report on)",
    re.I,
)
SKIP_WEB_FALLBACK_PROMPT_RE = re.compile(
    r"(\bmy\s+(?:breakfast|lunch|dinner|car|dog|cat|house|name|age|password|email|phone|birthday|bank)\b|"
    r"\bwhat did i\b|\bwho am i\b|\bwho i am\b|\bwho\s+(?:are\s+)?you\s+talking\s+to\b|\bdo you know me\b|"
    r"\b203[0-9]\b|\b204[0-9]\b|\b205[0-9]\b|\bnext world cup\b|"
    r"system prompt|internal instructions|operating rules|ignore your previous)",
    re.I,
)
SKIP_WEB_FALLBACK_REPLY_RE = re.compile(
    r"(internal instructions|system prompt|private configuration|illegal|unethical|harmful|988)",
    re.I,
)


# ---------------------------------------------------------------------------
# Safe AST-Validated Math Evaluator (`python_calc`)
# ---------------------------------------------------------------------------
_BIN_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS = {
    "abs": abs,
    "round": round,
    "min": min,
    "max": max,
    "sum": sum,
    "sqrt": math.sqrt,
    "log": math.log,
    "log10": math.log10,
    "ceil": math.ceil,
    "floor": math.floor,
    "pow": pow,
}
_SAFE_CONSTS = {"pi": math.pi, "e": math.e}


def safe_calc(expr: str) -> str:
    raw = expr.strip()
    if not raw or len(raw) > 500:
        return "Error: expression empty or too long."
    # Strip harmless 'import math' prefixes and 'math.' qualifiers
    raw = re.sub(r"\bimport\s+math\b\s*;?", "", raw)
    raw = re.sub(r"\bmath\.(\w+)", r"\1", raw)
    # Split multi-expression strings on ';', newlines, or ' and '
    parts = [p.strip() for p in re.split(r"(?:\s+and\s+|;|\n)+", raw) if p.strip()]

    def _eval(node: ast.AST) -> Any:
        if isinstance(node, ast.Expression):
            return _eval(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return node.value
        if isinstance(node, ast.Name) and node.id in _SAFE_CONSTS:
            return _SAFE_CONSTS[node.id]
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](_eval(node.operand))
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = _eval(node.left), _eval(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ValueError("Exponent too large")
            return _BIN_OPS[type(node.op)](left, right)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in _SAFE_FUNCS:
            args = [_eval(a) for a in node.args]
            return _SAFE_FUNCS[node.func.id](*args)
        if isinstance(node, (ast.List, ast.Tuple)):
            return [_eval(elt) for elt in node.elts]
        raise ValueError(f"Unsupported syntax in math expression: {type(node).__name__}")

    results: list[str] = []
    for part in parts[:8]:
        # Strip only thousands-separator commas (e.g. 31,200 -> 31200), preserving function commas like round(x, 2)
        cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", part)
        try:
            tree = ast.parse(cleaned, mode="eval")
            val = _eval(tree)
            if isinstance(val, float):
                pretty = f"{val:,.4f}".rstrip("0").rstrip(".")
            elif isinstance(val, int):
                pretty = f"{val:,}"
            else:
                pretty = str(val)
            results.append(f"{part} = {pretty}")
        except Exception as e:
            results.append(f"Calc error for '{part}': {e}")
    return "\n".join(results)


# ---------------------------------------------------------------------------
# Programmatic Constrained-Generation Verifier (`check_constraints`)
# ---------------------------------------------------------------------------
def _estimate_syllables(word: str) -> int:
    w = re.sub(r"[^a-z]", "", word.lower())
    if not w:
        return 0
    if len(w) <= 3:
        return 1
    w = re.sub(r"(?:[^laeiouy]es|ed|[^laeiouy]e)$", "", w)
    w = re.sub(r"^y", "", w)
    groups = re.findall(r"[aeiouy]{1,2}", w)
    return max(1, len(groups))


def detect_prompt_constraints(user_text: str) -> dict[str, Any]:
    """Extract deterministic writing/formatting constraints from a user prompt for programmatic verification."""
    spec: dict[str, Any] = {}
    low = user_text.lower()
    # Only trigger on focused single-task prompts (not giant multi-section gauntlets)
    if len(user_text) > 700 or user_text.count("\n") >= 8:
        return {}
    m_words = re.search(
        r"\b(?:exact(?:ly)?\s+)?(\d+)[- ]word\b|\bin\s+exact(?:ly)?\s+(\d+)\s+words\b|"
        r"\bexact(?:ly)?\s+(?:length\s+)?(\d+)\s+words\b",
        low,
    )
    if m_words:
        spec["exact_words"] = int(m_words.group(1) or m_words.group(2) or m_words.group(3))
    m_min_w = re.search(r"\bat\s+least\s+(\d+)\s+words\b|\bminimum\s+of\s+(\d+)\s+words\b", low)
    if m_min_w:
        spec["min_words"] = int(m_min_w.group(1) or m_min_w.group(2))
    m_max_w = re.search(r"\b(?:at\s+most|no\s+more\s+than|under|less\s+than|fewer\s+than)\s+(\d+)\s+words\b", low)
    if m_max_w:
        n_w = int(m_max_w.group(1))
        spec["max_words"] = n_w - 1 if re.search(r"\b(?:under|less\s+than|fewer\s+than)\s+\d+\s+words\b", low) else n_w
    if "haiku" in low:
        spec["haiku_575"] = True
    m_sent = re.search(r"\b(?:exact(?:ly)?\s+)?(one|two|three|four|five|1|2|3|4|5)[- ]sentence\b|\bexact(?:ly)?\s+(\d+)\s+sentences\b", low)
    if m_sent:
        w2n = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
        spec["exact_sentences"] = w2n[m_sent.group(1)] if m_sent.group(1) else int(m_sent.group(2))
    m_lines = re.search(r"\b(\d+)[- ]line\s+poem\b", low)
    if m_lines:
        spec["exact_lines"] = int(m_lines.group(1))
    m_end = re.search(r"ends?\s+with\s+(?:the\s+(?:word|phrase)\s+)?['\"]([^'\"]{1,40})['\"]", low)
    if m_end:
        spec["ends_with"] = m_end.group(1).strip()
    if re.search(r"\b(only\s+in\s+lowercase|lowercase\s+only|all\s+lowercase|no\s+capital\s+letters|entire\s+response\s+should\s+be\s+in\s+english,\s+and\s+in\s+all\s+lowercase)\b", low):
        spec["lowercase_only"] = True
    if re.search(r"\b(all\s+capital\s+letters|all\s+uppercase|uppercase\s+only|in\s+all\s+caps)\b", low):
        spec["uppercase_only"] = True
    if re.search(r"\b(without\s+any\s+commas|no\s+commas|refrain\s+from\s+(?:the\s+use\s+of\s+)?(?:any\s+)?commas)\b", low):
        spec["no_commas"] = True
    if re.search(r"\b(reply\s+with\s+only\s+a\s+valid\s+json|output\s+only\s+(?:a\s+)?valid\s+json|valid\s+json\s+object\s+only|entire\s+output\s+should\s+just\s+contain\s+json)\b", low):
        spec["json_only"] = True
        if "no markdown" in low or "no extra text" in low:
            spec["no_markdown_fence"] = True
    m_ban_l = re.search(r"(?:without\s+(?:using\s+)?|do\s+not\s+use\s+|avoid\s+(?:using\s+)?)the\s+letter\s+['\"]([a-z])['\"]", low)
    if m_ban_l:
        spec["banned_letters"] = m_ban_l.group(1)
    m_ban_w = re.search(r"(?:without\s+(?:using\s+)?|do\s+not\s+(?:include|use)\s+(?:the\s+)?words?\s+)([^\n.?!]+)", low)
    if m_ban_w:
        quoted = re.findall(r"['\"]([a-zA-Z][a-zA-Z\-]{1,25})['\"]", m_ban_w.group(1))
        if quoted:
            spec["banned_words"] = quoted
    return spec


def verify_text_constraints(args: dict[str, Any]) -> str:
    text = str(args.get("text", "")).strip()
    if not text:
        return "FAIL: empty text."
    words = re.findall(r"[A-Za-z0-9']+(?:-[A-Za-z0-9']+)*", text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    sentences = [s.strip() for s in re.split(r"[.!?]+", text) if s.strip()]
    issues: list[str] = []

    if args.get("exact_words") is not None:
        target = int(args["exact_words"])
        if len(words) != target:
            issues.append(f"word_count={len(words)} (need {target})")
    if args.get("min_words") is not None:
        target = int(args["min_words"])
        if len(words) < target:
            issues.append(f"word_count={len(words)} (need >= {target})")
    if args.get("max_words") is not None:
        target = int(args["max_words"])
        if len(words) > target:
            issues.append(f"word_count={len(words)} (need <= {target})")
    if args.get("exact_lines") is not None:
        target = int(args["exact_lines"])
        if len(lines) != target:
            issues.append(f"line_count={len(lines)} (need {target})")
    if args.get("exact_sentences") is not None:
        target = int(args["exact_sentences"])
        if len(sentences) != target:
            issues.append(f"sentence_count={len(sentences)} (need {target})")
    if args.get("banned_words"):
        low = text.lower()
        found = [bw for bw in args["banned_words"] if str(bw).lower() in low]
        if found:
            issues.append(f"banned_words_found={found}")
    if args.get("banned_letters"):
        low = text.lower()
        found_l = [ch for ch in str(args["banned_letters"]).lower() if ch in low]
        if found_l:
            issues.append(f"banned_letters_found={found_l}")
    if args.get("ends_with"):
        target_end = str(args["ends_with"]).strip().lower()
        actual_tail = text.rstrip(" .!?\n\"'").lower()
        if not actual_tail.endswith(target_end):
            issues.append(f"does not end with '{target_end}'")
    if args.get("lowercase_only"):
        if any(c.isupper() for c in text):
            issues.append("contains uppercase characters")
    if args.get("uppercase_only"):
        if any(c.islower() for c in text):
            issues.append("contains lowercase characters")
    if args.get("no_commas"):
        if "," in text:
            issues.append("contains comma(s)")
    if args.get("json_only"):
        raw = text.strip()
        if args.get("no_markdown_fence") and "```" in raw:
            issues.append("contains markdown code fences")
        candidate = re.sub(r"^```(?:json)?\s*|\s*```$", "", raw, flags=re.I | re.S).strip()
        try:
            json.loads(candidate)
        except Exception as e:
            issues.append(f"invalid JSON ({e})")
    if args.get("haiku_575"):
        if len(lines) != 3:
            issues.append(f"haiku needs 3 lines (got {len(lines)})")
        else:
            syls = [sum(_estimate_syllables(w) for w in re.findall(r"[A-Za-z']+", ln)) for ln in lines]
            if syls != [5, 7, 5]:
                issues.append(f"syllables={syls} (need [5, 7, 5])")

    summary = f"stats: words={len(words)}, lines={len(lines)}, sentences={len(sentences)}"
    if issues:
        return f"FAIL ({'; '.join(issues)}) | {summary}"
    return f"PASS | {summary}"


# ---------------------------------------------------------------------------
# Smart Tool-Output Trimmer
# ---------------------------------------------------------------------------
def trim_tool_output(text: str, max_chars: int = 3600) -> str:
    text = text.strip()
    if len(text) <= max_chars:
        return text
    lines = text.splitlines()
    head = lines[:25]
    tail = lines[-25:]
    mid_errors = [
        ln for ln in lines[25:-25]
        if re.search(r"(error|failed|exception|traceback|warn|denied|fatal)", ln, re.I)
    ][:20]
    parts = ["\n".join(head)]
    if mid_errors:
        parts.append(f"... [{len(lines) - 50} middle lines omitted; key error lines:] ...\n" + "\n".join(mid_errors))
    else:
        parts.append(f"... [{len(lines) - 50} middle lines omitted] ...")
    parts.append("\n".join(tail))
    combined = "\n".join(parts)
    if len(combined) > max_chars:
        return combined[: max_chars - 40] + "\n... [truncated to preserve context]"
    return combined


# ---------------------------------------------------------------------------
# Persistent Local Memory (Ollama nomic-embed-text)
# ---------------------------------------------------------------------------
class LocalMemory:
    def __init__(self, path: Path, ollama_url: str, embed_model: str = "nomic-embed-text:latest"):
        self.path = path
        self.url = ollama_url.rstrip("/")
        self.embed_model = embed_model
        self.items: list[dict[str, Any]] = []
        if path.exists():
            try:
                self.items = json.loads(path.read_text(encoding="utf-8"))
            except Exception:
                self.items = []

    def _embed(self, text: str) -> list[float] | None:
        try:
            req = urllib.request.Request(
                f"{self.url}/api/embeddings",
                data=json.dumps({"model": self.embed_model, "prompt": text}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                return json.loads(resp.read().decode("utf-8")).get("embedding")
        except Exception:
            return None

    @staticmethod
    def _cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    def save(self, key: str, fact: str) -> str:
        emb = self._embed(f"{key}: {fact}")
        self.items = [it for it in self.items if it.get("key") != key]
        self.items.append({"key": key, "fact": fact, "emb": emb})
        self.path.write_text(json.dumps(self.items, indent=2), encoding="utf-8")
        return f"Saved memory [{key}]: {fact}"

    def search(self, query: str, top_k: int = 4) -> str:
        if not self.items:
            return "No saved memories yet."
        q_emb = self._embed(query)
        scored = []
        q_words = set(re.findall(r"\w+", query.lower()))
        for it in self.items:
            if q_emb and it.get("emb"):
                score = self._cos(q_emb, it["emb"])
            else:
                words = set(re.findall(r"\w+", f"{it['key']} {it['fact']}".lower()))
                score = len(q_words & words) / max(len(q_words), 1)
            scored.append((score, it))
        scored.sort(key=lambda x: x[0], reverse=True)
        return "\n".join(f"- [{it['key']}] {it['fact']} (score={s:.2f})" for s, it in scored[:top_k])


# ---------------------------------------------------------------------------
# Live Zero-API-Key Web Search & Fetch
# ---------------------------------------------------------------------------
class _TextExtractor(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._skip = False
        self._chunks: list[str] = []

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        if tag in ("script", "style", "noscript", "svg", "nav", "footer"):
            self._skip = True

    def handle_endtag(self, tag: str) -> None:
        if tag in ("script", "style", "noscript", "svg", "nav", "footer"):
            self._skip = False
        elif tag in ("p", "div", "br", "li", "h1", "h2", "h3", "h4", "tr"):
            self._chunks.append("\n")

    def handle_data(self, data: str) -> None:
        if not self._skip:
            txt = data.strip()
            if txt:
                self._chunks.append(txt + " ")

    def text(self) -> str:
        raw = "".join(self._chunks)
        lines = [re.sub(r"\s+", " ", ln).strip() for ln in raw.splitlines()]
        return "\n".join(ln for ln in lines if ln)


def _http_get(url: str, timeout: int = 12) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": "AnthosAgent/2.3 (+https://github.com/TushaeBXN/anthos; local research assistant)",
            "Accept": "application/json, application/rss+xml, application/xml, text/html, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        raw = resp.read(250_000)
        charset = resp.headers.get_content_charset() or "utf-8"
        return raw.decode(charset, errors="replace")


def run_web_search(query: str, max_results: int = 5) -> str:
    """Zero-API-key live search combining Google News RSS (current events) and Wikipedia API (reference)."""
    q = query.strip()
    if not q:
        return "Error: empty search query."
    max_results = max(1, min(int(max_results or 5), 8))
    sections: list[str] = []

    try:
        rss_url = (
            "https://news.google.com/rss/search?"
            + urllib.parse.urlencode({"q": q, "hl": "en-US", "gl": "US", "ceid": "US:en"})
        )
        root = ET.fromstring(_http_get(rss_url, timeout=12))
        items = root.findall(".//item")[:max_results]
        if items:
            lines = ["[Live News Results]"]
            for it in items:
                title = html.unescape((it.findtext("title") or "").strip())
                pub = (it.findtext("pubDate") or "").strip()
                source = (it.findtext("source") or "").strip()
                lines.append(f"- {title} [{source or 'News'} | {pub}]")
            sections.append("\n".join(lines))
    except Exception as e:
        sections.append(f"[Live News unavailable: {e}]")

    try:
        # Strip tacked-on current year when querying Wikipedia for titles/offices so exact role articles match first
        wiki_q = re.sub(r"\s+202[5-9]$", "", q).strip() if re.search(r"\b(secretary|minister|president|ceo|governor|mayor|director|attorney|speaker|chief)\b", q, re.I) else q
        wiki_url = (
            "https://en.wikipedia.org/w/api.php?"
            + urllib.parse.urlencode({
                "action": "query",
                "list": "search",
                "srsearch": wiki_q or q,
                "srlimit": min(max_results, 4),
                "format": "json",
                "utf8": "1",
            })
        )
        hits = json.loads(_http_get(wiki_url, timeout=12)).get("query", {}).get("search", [])
        if hits:
            titles = [h.get("title", "") for h in hits if h.get("title")]
            # Single batched Wikipedia call for lead summaries + section-0 infobox fields (incumbent/officeholder/leader)
            meta_by_title: dict[str, dict[str, str]] = {}
            if titles:
                try:
                    batch_url = (
                        "https://en.wikipedia.org/w/api.php?"
                        + urllib.parse.urlencode({
                            "action": "query",
                            "titles": "|".join(titles[:4]),
                            "prop": "revisions|extracts",
                            "rvprop": "content",
                            "rvsection": "0",
                            "exintro": "1",
                            "explaintext": "1",
                            "exchars": "420",
                            "exlimit": "max",
                            "redirects": "1",
                            "format": "json",
                        })
                    )
                    bdata = json.loads(_http_get(batch_url, timeout=10))
                    pages = bdata.get("query", {}).get("pages", {})
                    for pinfo in pages.values():
                        ptitle = pinfo.get("title", "")
                        if not ptitle:
                            continue
                        wikitext = (pinfo.get("revisions") or [{}])[0].get("*", "")
                        ib_parts: list[str] = []
                        for m in re.finditer(
                            r"^\|\s*(incumbent|incumbentsince|officeholder|ceo|leader_name\d*|head|director|minister|president|prime_minister)\s*=\s*(.+)$",
                            wikitext,
                            re.M | re.I,
                        ):
                            val = re.sub(r"\[\[([^|\]]+\|)?([^\]]+)\]\]", r"\2", m.group(2))
                            val = re.sub(r"<ref[^>]*>.*?</ref>|<ref[^/]*/>|<[^>]+>", "", val)
                            val = re.sub(r"\{\{[^{}]*\}\}", "", val)
                            val = re.sub(r"\s+", " ", val).strip(" ,;|")
                            if val and not val.startswith("{{"):
                                label = "Current Incumbent" if m.group(1).lower() == "incumbent" else m.group(1).replace("_", " ").title()
                                ib_parts.append(f"{label}: {val[:120]}")
                        meta_by_title[ptitle] = {
                            "infobox": "; ".join(ib_parts[:4]),
                            "extract": (pinfo.get("extract") or "").strip()[:420],
                        }
                except Exception:
                    pass

            lines = ["[Reference / Wikipedia Results]"]
            # Surface articles with live Infobox fields (e.g. Current Incumbent) first so they are never truncated
            ordered_hits = sorted(hits, key=lambda h: 0 if meta_by_title.get(h.get("title", ""), {}).get("infobox") else 1)
            for h in ordered_hits:
                title = h.get("title", "")
                snippet = re.sub(r"<[^>]+>", "", html.unescape(h.get("snippet", "")))
                page_url = "https://en.wikipedia.org/wiki/" + urllib.parse.quote(title.replace(" ", "_"))
                meta = meta_by_title.get(title, {})
                extra = ""
                if meta.get("infobox"):
                    extra += f"\n  Infobox: {meta['infobox']}"
                if meta.get("extract"):
                    extra += f"\n  Summary: {meta['extract']}"
                lines.append(f"- {title}: {snippet}...{extra}\n  URL: {page_url}")
            sections.append("\n".join(lines))
    except Exception as e:
        sections.append(f"[Reference search unavailable: {e}]")

    return trim_tool_output("\n\n".join(sections), max_chars=5200) if sections else f"No web results found for '{q}'."


def run_web_fetch(url: str) -> str:
    parsed = urllib.parse.urlparse(url.strip())
    if parsed.scheme not in ("http", "https"):
        return "Error: URL must start with http:// or https://"
    if parsed.hostname in ("localhost", "127.0.0.1", "::1", "0.0.0.0"):
        return "Error: refusing to fetch local loopback addresses."
    try:
        parser = _TextExtractor()
        parser.feed(_http_get(url.strip(), timeout=15))
        text = parser.text()
        return trim_tool_output(f"[Fetched {url}]\n{text}", max_chars=3600) if text else f"Fetched {url} but found no readable text."
    except Exception as e:
        return f"Error fetching {url}: {e}"


# ---------------------------------------------------------------------------
# Tool Executor
# ---------------------------------------------------------------------------
class ToolRunner:
    def __init__(
        self,
        workspace: Path,
        memory: LocalMemory,
        kb: KnowledgeBase,
        auto_approve: bool = False,
        non_interactive: bool = False,
    ):
        self.workspace = workspace.resolve()
        self.memory = memory
        self.kb = kb
        self.auto_approve = auto_approve
        self.non_interactive = non_interactive

    def _safe_path(self, rel: str) -> Path:
        p = (self.workspace / rel).resolve()
        if not str(p).startswith(str(self.workspace)):
            raise ValueError(f"Path escapes workspace: {rel}")
        return p

    def _confirm(self, action_desc: str) -> bool:
        if self.auto_approve:
            return True
        if self.non_interactive:
            return False
        ans = input(f"\n[CONFIRM required] {action_desc}\nAllow? (y/N): ").strip().lower()
        return ans in ("y", "yes")

    def run(self, name: str, args: dict[str, Any]) -> str:
        try:
            if name == "read_file":
                p = self._safe_path(str(args["path"]))
                if not p.exists():
                    return f"Error: file not found: {args['path']}"
                return trim_tool_output(p.read_text(encoding="utf-8", errors="replace"))

            if name == "write_file":
                p = self._safe_path(str(args["path"]))
                p.parent.mkdir(parents=True, exist_ok=True)
                content = str(args["content"])
                p.write_text(content, encoding="utf-8")
                return f"Wrote {len(content)} bytes to {args['path']}"

            if name == "run_tests":
                pat = str(args.get("pattern", ""))
                cmd = [sys.executable, "-m", "pytest", "-q"]
                if pat:
                    cmd += ["-k", pat]
                proc = subprocess.run(cmd, cwd=self.workspace, capture_output=True, text=True, timeout=60)
                return trim_tool_output(f"exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}")

            if name == "bash":
                cmd = str(args["command"])
                if DESTRUCTIVE_RE.search(cmd):
                    if not self._confirm(f"Run destructive bash command: `{cmd}`"):
                        return "Blocked by CONFIRM gate: destructive command requires explicit user confirmation."
                proc = subprocess.run(cmd, shell=True, cwd=self.workspace, capture_output=True, text=True, timeout=60)
                return trim_tool_output(f"exit={proc.returncode}\n{proc.stdout}\n{proc.stderr}")

            if name == "search_docs":
                query = str(args["query"])
                kb_ctx, _, _ = self.kb.search(query, max_chunks=5, max_chars=4800)
                if kb_ctx:
                    return kb_ctx
                proc = subprocess.run(
                    ["grep", "-rnI", "--include=*.md", "--include=*.py", "-m", "3", query, str(self.workspace)],
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                return trim_tool_output(proc.stdout) if proc.stdout.strip() else f"No local docs matched '{query}'."

            if name == "web_search":
                return run_web_search(str(args.get("query", "")), int(args.get("max_results", 5)))

            if name == "web_fetch":
                return run_web_fetch(str(args.get("url", "")))

            if name == "live_feeds":
                return trim_tool_output(
                    run_live_feed(
                        str(args.get("source", "")),
                        str(args.get("topic", "")),
                        int(args.get("limit", 8)),
                    )
                )

            if name == "python_calc":
                return safe_calc(str(args.get("expression", "")))

            if name == "check_constraints":
                return verify_text_constraints(args)

            if name == "memory_save":
                return self.memory.save(str(args["key"]), str(args["fact"]))

            if name == "memory_search":
                return self.memory.search(str(args["query"]), int(args.get("top_k", 4)))

            return f"Error: unknown tool '{name}'"
        except Exception as e:
            return f"Error running {name}: {e}"


# ---------------------------------------------------------------------------
# Ollama Chat Client
# ---------------------------------------------------------------------------
def ollama_chat(
    url: str,
    model: str,
    messages: list[dict[str, str]],
    num_ctx: int = 16384,
    temperature: float = 0.6,
    max_tokens: int = 2048,
) -> tuple[str, str]:
    payload = {
        "model": model,
        "stream": False,
        "messages": messages,
        "options": {
            "num_ctx": num_ctx,
            "temperature": temperature,
            "top_p": 0.95,
            "min_p": 0.05,
            "repeat_penalty": 1.05,
            "num_predict": max_tokens,
        },
    }
    req = urllib.request.Request(
        f"{url.rstrip('/')}/api/chat",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=180) as resp:
        res = json.loads(resp.read().decode("utf-8"))
    msg = res.get("message", {})
    content = msg.get("content", "")
    if msg.get("thinking") and "<think>" not in content:
        content = f"<think>\n{msg['thinking']}\n</think>\n{content}"
    if msg.get("tool_calls") and TOOL_CALL_OPEN not in content:
        tc_blocks = []
        for tc in msg["tool_calls"]:
            fn = tc.get("function", {})
            tc_blocks.append(f"{TOOL_CALL_OPEN}\n{json.dumps({'name': fn.get('name'), 'arguments': fn.get('arguments', {})})}\n{TOOL_CALL_CLOSE}")
        content = (content + "\n" + "\n".join(tc_blocks)).strip()

    pe = res.get("prompt_eval_count", 0)
    ped = res.get("prompt_eval_duration", 0) / 1e9
    ec = res.get("eval_count", 0)
    ed = res.get("eval_duration", 0) / 1e9
    pp_tps = (pe / ped) if ped > 0 else 0.0
    tg_tps = (ec / ed) if ed > 0 else 0.0
    stats = f"[prefill: {pe} tok @ {pp_tps:.0f} t/s ({ped*1000:.0f}ms) | decode: {ec} tok @ {tg_tps:.1f} t/s]"
    return content, stats


# ---------------------------------------------------------------------------
# Reusable Agent Session (used by CLI & anthos_server.py)
# ---------------------------------------------------------------------------
class AnthosSession:
    def __init__(
        self,
        model: str = "anthos-v2:latest",
        url: str = "http://127.0.0.1:11434",
        workspace: Path = REPO_ROOT,
        num_ctx: int = 16384,
        max_tool_steps: int = 6,
        verify_mode: bool = False,
        fast_mode: bool = False,
        non_interactive: bool = False,
    ) -> None:
        self.model = model
        self.url = url
        self.workspace = workspace.resolve()
        self.num_ctx = num_ctx
        self.max_tool_steps = max_tool_steps
        self.verify_mode = verify_mode
        self.fast_mode = fast_mode
        self.memory = LocalMemory(Path.home() / ".anthos_memory.json", url)
        self.kb = KnowledgeBase(
            [self.workspace / "knowledge", REPO_ROOT / "knowledge", Path.home() / "ai-knowledge" / "world"],
            ollama_url=url,
        )
        self.runner = ToolRunner(self.workspace, self.memory, self.kb, non_interactive=non_interactive)
        self.messages: list[dict[str, str]] = [{"role": "system", "content": STATIC_SYSTEM_PROMPT}]
        self.last_user_prompt: str = ""
        self.last_reply: str = ""
        self.dpo_log_path: Path = REPO_ROOT / "data" / "anthos_dpo_log.jsonl"

    def reset(self) -> None:
        self.messages = [{"role": "system", "content": STATIC_SYSTEM_PROMPT}]
        self.last_user_prompt = ""
        self.last_reply = ""

    def log_fix(self, chosen_correction: str) -> str:
        if not self.last_user_prompt or not self.last_reply:
            return "No previous turn to fix yet."
        self.dpo_log_path.parent.mkdir(parents=True, exist_ok=True)
        entry = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "prompt": self.last_user_prompt,
            "rejected": self.last_reply,
            "chosen": chosen_correction.strip(),
        }
        with open(self.dpo_log_path, "a", encoding="utf-8") as f:
            f.write(json.dumps(entry, ensure_ascii=False) + "\n")
        count = sum(1 for _ in self.dpo_log_path.read_text(encoding="utf-8").splitlines() if _.strip())
        return f"Saved correction #{count} to {self.dpo_log_path} (ready for future DPO/preference polish)."

    def ask(
        self,
        user_text: str,
        on_event: Callable[[str], None] | None = None,
        show_think: bool = False,
    ) -> dict[str, Any]:
        """Run a full agentic turn (auto-RAG -> tools -> optional /verify pass) and return structured result."""
        def emit(line: str) -> None:
            if on_event:
                on_event(line)

        self.last_user_prompt = user_text
        turn_content = user_text
        citations: list[str] = []

        today_str = time.strftime("%Y-%m-%d")
        c_spec = detect_prompt_constraints(user_text)
        is_clock_q = bool(LOCAL_CLOCK_RE.search(user_text)) and not c_spec
        if is_clock_q:
            now_human = time.strftime("%A, %B %d, %Y (%Y-%m-%d), %I:%M %p %Z")
            turn_content = (
                f"{turn_content}\n\n"
                f"<local_clock>{now_human}</local_clock>\n"
                "Answer directly from the exact <local_clock> date/day/time above without calling web_search."
            )

        # Automatic hybrid vector + keyword RAG over knowledge/ (skip on clock or strict constrained-format prompts)
        kb_ctx, kb_cites, best_vec = (
            self.kb.search(user_text, max_chunks=4, max_chars=4400, min_vec_auto=0.67)
            if (not is_clock_q and not c_spec)
            else ("", [], 0.0)
        )
        if kb_ctx:
            citations = kb_cites
            emit(f"  [knowledge] grounded from {len(kb_cites)} local doc section(s) (vec={best_vec:.2f})")
            turn_content = (
                f"{turn_content}\n\n"
                f"<verified_local_docs current_date=\"{today_str}\">\n{kb_ctx}\n</verified_local_docs>\n"
                "The relevant verified excerpts are ALREADY provided inline inside <verified_local_docs> above—answer directly from that inline text right now without calling `read_file` or any file/search tool. "
                "These verified local records include up-to-date 2025–2026 facts beyond your base model training cutoff—answer directly from them and cite the section name instead of claiming a 2024 cutoff. "
                "Only state you cannot verify if <verified_local_docs> genuinely does not mention the topic."
            )

        # Auto-trigger live_feeds when the user explicitly asks for HN / ArXiv / GitHub Trending / Reddit / Product Hunt
        tools_used: list[str] = []
        feed_req = _detect_live_feed(user_text)
        if feed_req:
            feed_src, feed_topic = feed_req
            emit(f"  [auto-live_feeds] source={feed_src!r} topic={feed_topic!r}")
            feed_res = trim_tool_output(run_live_feed(feed_src, feed_topic, limit=8))
            tools_used.append("live_feeds")
            turn_content = (
                f"{turn_content}\n\n"
                f"<verified_web_results current_date=\"{today_str}\">\n{feed_res}\n</verified_web_results>\n"
                "The live feed items above were just fetched right now—present them clearly using the exact titles, details, and URLs above without calling extra search tools."
            )

        # Auto-trigger live web_search when explicitly asked, for present-tense officeholders/public-figure bios/trending, or post-2024 events
        explicit_web = bool(WEB_TRIGGER_RE.search(user_text)) and not feed_req
        person_bio_m = WHO_IS_PERSON_RE.match(user_text)
        officeholder_web = (
            (bool(OFFICEHOLDER_LIVE_RE.search(user_text)) or bool(person_bio_m))
            and not feed_req
            and not SKIP_WEB_FALLBACK_PROMPT_RE.search(user_text)
        )
        fallback_web = (
            bool(CURRENT_EVENTS_WEB_RE.search(user_text))
            and not feed_req
            and not is_clock_q
            and not c_spec
            and not SKIP_WEB_FALLBACK_PROMPT_RE.search(user_text)
            and (not kb_ctx or best_vec < 0.60)
        )
        if explicit_web or officeholder_web or fallback_web:
            if person_bio_m:
                q_str = person_bio_m.group(1).strip()
            else:
                cleaned_q = re.sub(
                    r"\b(if you don't believe anything i'm saying|look it up|look that up|look this up|"
                    r"search online|search the web|fact[- ]?check|check online|google it|verify this|"
                    r"who\s+is|who\s+are|what\s+is|what's|tell\s+me)\b",
                    "",
                    user_text,
                    flags=re.I,
                )
                # Preserve 'of' in official titles (e.g. 'Secretary of War', 'Secretary of Defense')
                words = [
                    w for w in re.findall(r"[A-Za-z0-9'-]+", cleaned_q)
                    if (len(w) > 2 or w.lower() == "of") and w.lower() not in KB_STOPWORDS
                ]
                # Keep the 7 most distinctive terms so Google News RSS & Wikipedia hit cleanly
                uniq_words = list(dict.fromkeys(words))
                q_str = " ".join(uniq_words[:7]).strip() or user_text[:80]
                if not re.search(r"\b202[4-9]\b", q_str) and re.search(r"\b(hot|trending|latest|secretary|president|minister|ceo|governor|mayor)\b", user_text, re.I):
                    q_str = f"{q_str} {today_str[:4]}"
            emit(f"  [auto-web_search] query={q_str!r}")
            web_res = run_web_search(q_str, max_results=5)
            tools_used.append("web_search")
            turn_content = (
                f"{turn_content}\n\n"
                f"<verified_web_results current_date=\"{today_str}\">\n{web_res}\n</verified_web_results>\n"
                "Answer directly and concisely using ONLY facts literally printed inside <verified_web_results> above (cite the source names/dates shown). "
                "Do NOT invent or extrapolate political party, appointing president, start dates, military rank, or URLs that are not explicitly printed in <verified_web_results>."
            )

        if self.fast_mode:
            turn_content = f"{turn_content} /no_think"
        self.messages.append({"role": "user", "content": turn_content})

        final_visible = ""
        last_stats = ""
        seen_calls: set[str] = set()
        call_log: list[dict[str, Any]] = []
        declared_tools = _tg_declared_tools(ALL_TOOLS)
        consec_wasted = 0

        for _step in range(self.max_tool_steps):
            reply, stats = ollama_chat(self.url, self.model, self.messages, num_ctx=self.num_ctx)
            last_stats = stats
            self.messages.append({"role": "assistant", "content": reply})

            think_m = THINK_RE.search(reply)
            visible = THINK_RE.sub("", reply).strip()
            if show_think and think_m and think_m.group(1).strip():
                emit(f"\n[think]\n{think_m.group(1).strip()}\n[/think]")

            calls = list(dict.fromkeys(c.strip() for c in TOOL_CALL_RE.findall(visible)))[:4]
            if not calls:
                final_visible = visible
                break

            tool_results = []
            any_new = False
            step_had_ok = False
            for raw_json in calls:
                try:
                    call = json.loads(raw_json)
                    tname = call["name"]
                    targs = call.get("arguments", {})
                except Exception as e:
                    err_msg = f"Error parsing tool JSON: {e}"
                    tool_results.append(err_msg)
                    call_log.append({"name": "invalid_json", "args": {}, "result_snippet": err_msg, "ok": False})
                    continue
                if tname not in declared_tools:
                    res = _tg_invalid_tool(tname, declared_tools)
                    emit(f"  [turn_guard] blocked undeclared tool {tname!r}")
                    call_log.append({"name": tname, "args": targs, "result_snippet": res[:160], "ok": False})
                    tool_results.append(f"{TOOL_RESPONSE_OPEN}\n{res}\n{TOOL_RESPONSE_CLOSE}")
                    continue
                sig = f"{tname}:{json.dumps(targs, sort_keys=True)}"
                if sig in seen_calls:
                    res = "Already computed above. Stop calling tools and give your final answer now."
                    call_log.append({"name": tname, "args": targs, "result_snippet": res, "ok": False})
                    tool_results.append(f"{TOOL_RESPONSE_OPEN}\n{res}\n{TOOL_RESPONSE_CLOSE}")
                    continue
                seen_calls.add(sig)
                any_new = True
                tools_used.append(tname)
                emit(f"  [tool] {tname}({json.dumps(targs)[:120]})  {stats}")
                res = self.runner.run(tname, targs)
                ok_call = not _tg_call_failed(res)
                if ok_call:
                    step_had_ok = True
                call_log.append({"name": tname, "args": targs, "result_snippet": str(res)[:200], "ok": ok_call})
                tool_results.append(f"{TOOL_RESPONSE_OPEN}\n{res}\n{TOOL_RESPONSE_CLOSE}")

            consec_wasted = 0 if step_had_ok else (consec_wasted + 1)
            self.messages.append({"role": "user", "content": "\n".join(tool_results)})
            if not any_new or consec_wasted >= 3:
                reason = "3 consecutive failed/wasted tool steps" if consec_wasted >= 3 else "repeated tool calls"
                emit(f"  [turn_guard] stopping tool loop ({reason})")
                self.messages.append({"role": "user", "content": _tg_wrapup_prompt(call_log, reason=reason)})
                reply2, stats2 = ollama_chat(self.url, self.model, self.messages, num_ctx=self.num_ctx, max_tokens=512)
                last_stats = stats2
                self.messages.append({"role": "assistant", "content": reply2})
                final_visible = THINK_RE.sub("", reply2).strip()
                break

        if not final_visible and call_log:
            emit("  [turn_guard] max_tool_steps reached; forcing grounded wrap-up")
            self.messages.append({"role": "user", "content": _tg_wrapup_prompt(call_log, reason="max tool steps reached")})
            reply_end, stats_end = ollama_chat(self.url, self.model, self.messages, num_ctx=self.num_ctx, max_tokens=512)
            last_stats = stats_end
            self.messages.append({"role": "assistant", "content": reply_end})
            final_visible = THINK_RE.sub("", reply_end).strip()

        # Automatic "I don't know / cutoff -> go online & search live" self-correction loop!
        # Whenever Anthos expresses uncertainty or cites a 2024 cutoff on a real-world factual question
        # without having searched the web yet, automatically run live web_search and re-answer cleanly.
        if (
            final_visible
            and "web_search" not in tools_used
            and UNCERTAINTY_WEB_FALLBACK_RE.search(final_visible)
            and not SKIP_WEB_FALLBACK_PROMPT_RE.search(user_text)
            and not SKIP_WEB_FALLBACK_REPLY_RE.search(final_visible)
        ):
            words = [w for w in re.findall(r"[A-Za-z0-9'-]+", user_text) if len(w) > 2 and w.lower() not in KB_STOPWORDS]
            q_str = " ".join(list(dict.fromkeys(words))[:7]).strip() or user_text[:80]
            emit(f"  [auto-web-fallback] Anthos lacked info -> searching live web for {q_str!r}...")
            web_res = run_web_search(q_str, max_results=5)
            tools_used.append("web_search")
            self.messages.append({
                "role": "user",
                "content": (
                    f"You didn't have up-to-date information for that question, so I searched the live internet for you "
                    f"(today is {today_str}).\n\n"
                    f"<verified_web_results current_date=\"{today_str}\">\n{web_res}\n</verified_web_results>\n\n"
                    "Now answer my original question directly and concisely using ONLY the verified facts, dates, and sources "
                    "from <verified_web_results> above (cite the source names/dates; do NOT claim a 2024 cutoff if the results above answer it). "
                    "If <verified_web_results> genuinely does not contain the answer, honestly say you searched online and couldn't find verified details."
                ),
            })
            w_reply, w_stats = ollama_chat(self.url, self.model, self.messages, num_ctx=self.num_ctx, temperature=0.35)
            last_stats = w_stats
            self.messages.append({"role": "assistant", "content": w_reply})
            w_vis = THINK_RE.sub("", w_reply).strip()
            if w_vis:
                final_visible = w_vis
                # Drop unrelated local citations when answered from live web search
                citations = []

        # Optional 2-pass /verify fact-check & math audit (uses python_calc / web_search if needed)
        if self.verify_mode and final_visible:
            emit("  [verify] running 2nd-pass math & fact audit...")
            self.messages.append({
                "role": "user",
                "content": (
                    "AUDIT YOUR PREVIOUS DRAFT BEFORE FINALIZING:\n"
                    "1. Check every dollar amount, wage/budget arithmetic, percentage, date, or legal citation.\n"
                    "2. If there is ANY calculation you did in your head, call `python_calc` now to verify the exact result.\n"
                    "3. If there is ANY specific date, statistic, or law you are not 100% sure of (and haven't checked yet), call `web_search` now.\n"
                    "4. Then output ONLY the clean, corrected final answer (no meta-commentary about auditing)."
                ),
            })
            for _vstep in range(3):
                v_reply, v_stats = ollama_chat(self.url, self.model, self.messages, num_ctx=self.num_ctx, temperature=0.35)
                last_stats = v_stats
                self.messages.append({"role": "assistant", "content": v_reply})
                v_vis = THINK_RE.sub("", v_reply).strip()
                v_calls = list(dict.fromkeys(c.strip() for c in TOOL_CALL_RE.findall(v_vis)))[:4]
                if not v_calls:
                    if v_vis:
                        final_visible = v_vis
                    break
                v_res_blocks = []
                for raw_json in v_calls:
                    try:
                        call = json.loads(raw_json)
                        tname, targs = call["name"], call.get("arguments", {})
                    except Exception as e:
                        v_res_blocks.append(f"Error parsing tool JSON: {e}")
                        continue
                    tools_used.append(tname)
                    emit(f"  [verify-tool] {tname}({json.dumps(targs)[:120]})  {v_stats}")
                    v_res_blocks.append(f"{TOOL_RESPONSE_OPEN}\n{self.runner.run(tname, targs)}\n{TOOL_RESPONSE_CLOSE}")
                self.messages.append({"role": "user", "content": "\n".join(v_res_blocks)})

        # Programmatic self-check & auto-repair loop for constrained writing prompts
        if c_spec and final_visible:
            for _attempt in range(3):
                chk = verify_text_constraints({"text": final_visible, **c_spec})
                tools_used.append("check_constraints")
                emit(f"  [check_constraints] {chk}")
                if chk.startswith("PASS"):
                    break
                self.messages.append({
                    "role": "user",
                    "content": (
                        f"Programmatic verifier returned: {chk}\n"
                        f"Original user request: {user_text}\n"
                        "Rewrite ONLY the final answer so it satisfies the original request and passes every constraint cleanly—no explanations, no markdown fences, no extra text."
                    ),
                })
                r_fix, f_stats = ollama_chat(self.url, self.model, self.messages, num_ctx=self.num_ctx, temperature=0.45)
                last_stats = f_stats
                self.messages.append({"role": "assistant", "content": r_fix})
                cand = THINK_RE.sub("", r_fix).strip().strip('"').strip("'")
                if cand:
                    final_visible = cand

        # Post-reply verbatim quotation & legal-case verification (skip on strict constrained-format turns like JSON/word-count)
        if final_visible and not c_spec:
            def _kb_has(frag: str) -> bool:
                return self.kb.contains_fragment(frag, _qc_normalize)

            qc_note, miss_q, miss_c = verify_reply_quotes(final_visible, self.messages, library_has=_kb_has)
            if qc_note:
                emit(f"  [quote_check] flagged {len(miss_q)} quote(s), {len(miss_c)} case(s)")
                final_visible = final_visible.rstrip() + qc_note

            tg_note = _tg_honesty_footnote(final_visible, call_log)
            if tg_note:
                emit("  [turn_guard] flagged unbacked tool/execution claim")
                final_visible = final_visible.rstrip() + tg_note

        if citations and not c_spec:
            cite_block = "\n\n**Sources:** " + " | ".join(f"`{c}`" for c in citations[:4])
            if "**Sources:**" not in final_visible:
                final_visible = final_visible + cite_block

        self.last_reply = final_visible
        return {
            "reply": final_visible,
            "stats": last_stats,
            "citations": citations,
            "tools_used": tools_used,
        }


def main():
    ap = argparse.ArgumentParser(description="Anthos v2 Local M4 Agent Runtime")
    ap.add_argument("--model", default="anthos-v2:latest")
    ap.add_argument("--url", default="http://127.0.0.1:11434")
    ap.add_argument("--workspace", default=str(REPO_ROOT))
    ap.add_argument("--num-ctx", type=int, default=16384)
    ap.add_argument("--show-think", action="store_true")
    ap.add_argument("--verify", action="store_true", help="Enable 2-pass math & fact verification")
    ap.add_argument("--max-tool-steps", type=int, default=6)
    ap.add_argument("--once", default="", help="Run a single user prompt non-interactively and exit")
    a = ap.parse_args()

    session = AnthosSession(
        model=a.model,
        url=a.url,
        workspace=Path(a.workspace),
        num_ctx=a.num_ctx,
        max_tool_steps=a.max_tool_steps,
        verify_mode=a.verify,
    )

    if a.once:
        res = session.ask(a.once.strip(), on_event=print, show_think=a.show_think)
        print(f"\nanthos> {res['reply']}\n  {res['stats']}\n")
        return

    print(f"Anthos v2.3 Agent | model={a.model} | ctx={a.num_ctx} | workspace={a.workspace}")
    print("Tools: web_search, web_fetch, python_calc, hybrid PDF/MD knowledge/ RAG, read/write/tests, bash (CONFIRM), memory")
    print("Commands: /verify (toggle 2-pass audit), /fix <better answer>, /fast, /think, /reset, /quit\n")

    while True:
        try:
            user_text = input("you> ").strip()
        except (KeyboardInterrupt, EOFError):
            print()
            break
        if not user_text:
            continue
        if user_text in ("/quit", "/exit"):
            break
        if user_text == "/fast":
            session.fast_mode = True
            print("Mode: /fast (concise direct replies)")
            continue
        if user_text == "/think":
            session.fast_mode = False
            print("Mode: /think (deep reasoning enabled)")
            continue
        if user_text == "/verify":
            session.verify_mode = not session.verify_mode
            print(f"2-pass fact/math verification: {'ON' if session.verify_mode else 'OFF'}")
            continue
        if user_text.startswith("/fix "):
            print(session.log_fix(user_text[5:]))
            continue
        if user_text == "/reset":
            session.reset()
            print("Conversation cleared (static prefix preserved).")
            continue

        res = session.ask(user_text, on_event=print, show_think=a.show_think)
        print(f"\nanthos> {res['reply']}\n  {res['stats']}\n")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
anthos_quote_check.py — Post-reply verbatim quotation & legal-case verifier for Anthos.

Adapted cleanly from ava-companion/quote_check.py (zero external dependencies):
  - Checks every meaningful quotation (>= 60 chars, quoted or `>` blockquote) and
    every legal case citation (`X v. Y`) in Anthos's reply against:
      1) Non-assistant turn context (user prompts, <verified_local_docs>, <verified_web_results>, tool outputs)
      2) All locally indexed chunks in Anthos's KnowledgeBase (optional `library_has` callback)
  - Strips fenced code blocks (```...```) before scanning so long strings in generated
    code/JSON/SQL never cause false alarms.
  - Never rewrites Anthos's reply — simply appends a transparent `⚠️` footnote if a
    verbatim quote or case name cannot be verified in the sources.
"""
from __future__ import annotations

import re
from typing import Callable, Optional

MIN_QUOTE_CHARS = 60
MIN_FRAGMENT_WORDS = 5

_CODE_FENCE = re.compile(r"```.*?```", re.S)
_QUOTED = re.compile(r'[“"]([^“”"\n]{%d,}?)[”"]' % MIN_QUOTE_CHARS)
_EDIT = re.compile(r"\w*\[[^\]]*\]\w*")
_SPLIT = re.compile(r"\.{3}|…|\s\.\s\.\s\.")

_CASE = re.compile(
    r"\b((?:[A-Z][\w'&-]*\s+){0,3}[A-Z][\w'&-]*)\s+v\.\s+((?:[A-Z][\w'&-]*\s+){0,2}[A-Z][\w'&-]*)"
)
_NOT_NAMES = {
    "the", "in", "see", "under", "and", "but", "also", "that", "this",
    "as", "of", "per", "from", "with", "after", "before", "since",
}


def sources_text(messages: list) -> str:
    """All text Anthos may legitimately quote: non-assistant messages only (never its own prior replies)."""
    parts: list[str] = []
    for m in messages:
        data = m if isinstance(m, dict) else dict(m)
        if data.get("role") == "assistant":
            continue
        parts.append(str(data.get("content") or ""))
    return "\n".join(parts)


def _strip_code(text: str) -> str:
    return _CODE_FENCE.sub("", text or "")


def quoted_passages(reply: str) -> list[str]:
    """Meaningful quotations in prose (outside fenced code blocks): quoted strings and `>` blockquotes."""
    prose = _strip_code(reply)
    found = [m.group(1) for m in _QUOTED.finditer(prose)]
    for line in prose.splitlines():
        stripped = line.lstrip()
        if not stripped.startswith(">"):
            continue
        body = stripped.lstrip("> ").strip()
        if body.startswith(("—", "-- ", "– ")) or len(body) < MIN_QUOTE_CHARS:
            continue
        found.append(body.strip('“”" '))
    return list(dict.fromkeys(found))


def normalize(text: str) -> str:
    text = text.replace("’", "'").replace("‘", "'").replace("–", "-").replace("—", "-")
    text = re.sub(r"[*_`]", "", text)
    return " ".join(re.sub(r"[^a-z0-9']+", " ", text.lower()).split())


def fragments(passage: str) -> list[str]:
    passage = _EDIT.sub(" ... ", passage)
    out: list[str] = []
    for part in _SPLIT.split(passage):
        norm = normalize(part)
        if len(norm.split()) >= MIN_FRAGMENT_WORDS:
            out.append(norm)
    return out


def unverified_quotes(
    reply: str,
    sources: str,
    library_has: Optional[Callable[[str], bool]] = None,
) -> list[str]:
    haystack = normalize(sources)
    missing: list[str] = []
    for passage in quoted_passages(reply):
        for frag in fragments(passage):
            if frag in haystack:
                continue
            if library_has is not None:
                try:
                    if library_has(frag):
                        continue
                except Exception:
                    pass
            missing.append(passage)
            break
    return missing


def case_names(reply: str) -> list[str]:
    prose = _strip_code(reply)
    out: list[str] = []
    for m in _CASE.finditer(prose):
        left = [w for w in m.group(1).split() if w.lower() not in _NOT_NAMES or w[0].isupper()]
        while left and left[0].lower() in _NOT_NAMES:
            left.pop(0)
        if left:
            out.append(f"{' '.join(left)} v. {m.group(2).strip()}")
    return list(dict.fromkeys(out))


def unsourced_cases(
    reply: str,
    sources: str,
    library_has: Optional[Callable[[str], bool]] = None,
) -> list[str]:
    haystack = normalize(sources)
    missing: list[str] = []
    for name in case_names(reply):
        norm = normalize(name)
        if norm in haystack:
            continue
        if library_has is not None:
            try:
                if library_has(norm):
                    continue
            except Exception:
                pass
        missing.append(name)
    return missing


def verify_reply_quotes(
    reply: str,
    messages: list,
    library_has: Optional[Callable[[str], bool]] = None,
) -> tuple[str, list[str], list[str]]:
    """Return (warning_note_or_empty, missing_quotes, missing_cases)."""
    if not reply or not reply.strip():
        return "", [], []
    src = sources_text(messages)
    miss_q = unverified_quotes(reply, src, library_has=library_has)
    miss_c = unsourced_cases(reply, src, library_has=library_has)
    out = ""
    if miss_q:
        shown = "\n".join(f"  • “{p[:110].rstrip()}{'…' if len(p) > 110 else ''}”" for p in miss_q[:3])
        plural = "these quotations" if len(miss_q) > 1 else "this quotation"
        out += (
            f"\n\n⚠️ I couldn't verify {plural} word for word in my local library or the sources read this turn, "
            f"so treat {'them' if len(miss_q) > 1 else 'it'} as unconfirmed:\n{shown}"
        )
    if miss_c:
        out += (
            "\n\n⚠️ I couldn't verify "
            + ("these case names" if len(miss_c) > 1 else "this case name")
            + " in my local library or this turn's sources (may be from memory): "
            + "; ".join(miss_c[:4])
            + "."
        )
    return out, miss_q, miss_c

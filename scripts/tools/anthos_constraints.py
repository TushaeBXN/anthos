#!/usr/bin/env python3
"""
anthos_constraints.py — General-purpose deterministic formatting & writing constraint verifier
for Anthos 1's Verification-First Compound AI Architecture.

Parses natural-language structural, lexical, length, case, punctuation, and format constraints
from ANY user prompt (zero dataset hardcoding), checks candidate replies deterministically,
and returns concrete violation diagnostics for Anthos's verify-and-repair loop.
"""
from __future__ import annotations

import json
import re
from typing import Any

_NUM_WORDS = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6,
    "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12,
}


def _to_int(tok: str) -> int | None:
    t = (tok or "").strip().lower()
    if t.isdigit():
        return int(t)
    return _NUM_WORDS.get(t)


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


def _count_words(text: str) -> int:
    return len(re.findall(r"\w+", text))


def _count_sentences(text: str) -> int:
    sents = [
        s.strip()
        for s in re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        if s.strip() and re.search(r"[A-Za-z0-9]", s)
    ]
    return max(len(sents), 1 if text.strip() else 0)


def _clean_token_list(raw: str) -> list[str]:
    """Extract quoted or comma/and-separated tokens from a natural-language list clause."""
    # First prefer explicitly quoted items if present
    quoted = re.findall(r"""['"`]([^'"`\n]{1,40})['"`]""", raw)
    if quoted:
        return [q.strip() for q in quoted if q.strip()]
    # Otherwise handle bracketed list like [word1, word2]
    br = re.search(r"\[([^\]]+)\]", raw)
    if br:
        parts = [p.strip().strip("'\"") for p in br.group(1).split(",")]
        return [p for p in parts if p and len(p) <= 40]
    # Otherwise split simple comma/and list
    cleaned = re.sub(r"\b(?:and|or)\b", ",", raw, flags=re.I)
    parts = [p.strip(" .;:?!'\"()") for p in cleaned.split(",")]
    return [p for p in parts if p and 1 <= len(p.split()) <= 3 and len(p) <= 32]


def detect_prompt_constraints(user_text: str) -> dict[str, Any]:
    """Detect deterministic formatting/writing constraints from a natural-language user prompt."""
    text = user_text or ""
    low = text.lower()
    spec: dict[str, Any] = {}

    # Skip giant multi-section benchmark gauntlets or code-only dumps
    if len(text) > 2200 or text.count("\n") >= 25:
        return {}

    # Detect explicit non-English language requests so we don't append an English checklist that nudges back to English
    non_en_lang = bool(
        re.search(
            r"\b(?:entire\s+response|respond|reply|answer|write)\s+[^.\n]{0,40}\bin\s+"
            r"(?:spanish|french|german|italian|portuguese|russian|arabic|hindi|korean|japanese|chinese|mandarin|"
            r"bengali|swahili|vietnamese|finnish|thai|turkish|dutch|polish|ukrainian|urdu|persian|farsi|nepali|"
            r"kannada|tamil|telugu|punjabi|gujarati|marathi|bulgarian|indonesian|hebrew|greek)\b|"
            r"\bno\s+other\s+language\s+is\s+allowed\b",
            low,
        )
    )
    if non_en_lang:
        spec["_non_english"] = True

    # 1. Word count constraints
    m_ex_w = re.search(
        r"\b(?:exact(?:ly)?\s+)?(\d+)[- ]word\b|\bin\s+exact(?:ly)?\s+(\d+)\s+words\b|"
        r"\bexact(?:ly)?\s+(?:length\s+)?(\d+)\s+words\b",
        low,
    )
    if m_ex_w:
        spec["exact_words"] = int(m_ex_w.group(1) or m_ex_w.group(2) or m_ex_w.group(3))

    m_min_w = re.search(
        r"\b(?:at\s+least|minimum\s+of|no\s+(?:fewer|less)\s+than|more\s+than)\s+(\d+)\s+words\b",
        low,
    )
    if m_min_w:
        n = int(m_min_w.group(1))
        spec["min_words"] = n + 1 if "more than" in m_min_w.group(0) else n

    m_max_w = re.search(
        r"\b(?:at\s+most|no\s+more\s+than|under|less\s+than|fewer\s+than|maximum\s+of)\s+(\d+)\s+words\b",
        low,
    )
    if m_max_w:
        n = int(m_max_w.group(1))
        strict = bool(re.search(r"\b(?:under|less\s+than|fewer\s+than)\b", m_max_w.group(0)))
        spec["max_words"] = n - 1 if strict else n

    # 2. Sentence count constraints
    m_min_s = re.search(r"\b(?:at\s+least|minimum\s+of|more\s+than)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+sentences?\b", low)
    if m_min_s:
        n = _to_int(m_min_s.group(1))
        if n:
            spec["min_sentences"] = n + 1 if "more than" in m_min_s.group(0) else n

    m_max_s = re.search(r"\b(?:at\s+most|no\s+more\s+than|under|less\s+than|fewer\s+than|maximum\s+of)\s+(\d+|one|two|three|four|five|six|seven|eight|nine|ten)\s+sentences?\b", low)
    if m_max_s:
        n = _to_int(m_max_s.group(1))
        if n:
            strict = bool(re.search(r"\b(?:under|less\s+than|fewer\s+than)\b", m_max_s.group(0)))
            spec["max_sentences"] = max(1, n - 1) if strict else n

    if "min_sentences" not in spec and "max_sentences" not in spec:
        m_ex_s = re.search(
            r"\b(?:exact(?:ly)?\s+)?(one|two|three|four|five|1|2|3|4|5)[- ]sentence\b|"
            r"\bexact(?:ly)?\s+(\d+|one|two|three|four|five)\s+sentences\b",
            low,
        )
        if m_ex_s:
            n = _to_int(m_ex_s.group(1) or m_ex_s.group(2))
            if n:
                spec["exact_sentences"] = n

    # 3. Haiku & line count
    if re.search(r"\bhaiku\b", low):
        spec["haiku_575"] = True
    m_lines = re.search(r"\b(\d+)[- ]line\s+poem\b", low)
    if m_lines:
        spec["exact_lines"] = int(m_lines.group(1))

    # 4. Paragraph divider `***` count & nth paragraph first word
    if "***" in text:
        m_para = re.search(r"\b(\d+|two|three|four|five|six)\s+paragraphs?\b", low)
        if m_para:
            n = _to_int(m_para.group(1))
            if n:
                spec["paragraphs_divider"] = n

    m_nth = re.search(
        r"\b(\d+|two|three|four|five)\s+paragraphs?\b.*?\b(?:paragraph\s+(\d+)|(\d+)(?:st|nd|rd|th)\s+paragraph)\s+"
        r"(?:must|should)\s+(?:start|begin)\s+with\s+(?:the\s+word\s+)?['\"]?([A-Za-z0-9'\-]+)['\"]?",
        text,
        re.I | re.S,
    )
    if m_nth:
        n_p = _to_int(m_nth.group(1))
        nth = int(m_nth.group(2) or m_nth.group(3))
        fw = m_nth.group(4).strip(" .,'\"")
        if n_p and nth and fw:
            spec["nth_paragraph_first_word"] = {"num_paragraphs": n_p, "nth": nth, "first_word": fw}

    # 5. Case constraints
    if re.search(
        r"\b(only\s+in\s+lowercase|lowercase\s+only|all\s+lowercase|all\s+lower\s+case|"
        r"all\s+letters\s+(?:in\s+your\s+response\s+)?(?:must\s+be\s+|should\s+be\s+)?lower\s*cased?(?:\s+letters)?|"
        r"no\s+capital\s+letters|not\s+a\s+single\s+letter[^.\n]{0,35}capitalized|"
        r"entire\s+(?:response|output|answer)\s+(?:should|must)\s+be\s+(?:in\s+english,?\s+and\s+)?(?:in\s+)?all\s+lower\s*case)\b",
        low,
    ):
        spec["lowercase_only"] = True
    if re.search(
        r"\b(all\s+capital\s+letters|all\s+uppercase|all\s+upper\s+case|uppercase\s+only|in\s+all\s+caps|"
        r"all\s+letters\s+(?:in\s+your\s+response\s+)?(?:must\s+be\s+|should\s+be\s+)?(?:capital|upper\s*case)|"
        r"entire\s+(?:response|output|answer)\s+(?:should|must)\s+be\s+(?:in\s+english,?\s+and\s+)?(?:in\s+)?all\s+capital\s+letters)\b",
        low,
    ):
        spec["uppercase_only"] = True

    m_caps_freq = re.search(
        r"\bwords?\s+with\s+all\s+capital\s+letters\s+(?:should|must)\s+appear\s+"
        r"(at\s+least|at\s+most|less\s+than|fewer\s+than|exact(?:ly)?)\s+(\d+)\s+times\b",
        low,
    )
    if m_caps_freq:
        spec["capital_word_freq"] = {"rel": m_caps_freq.group(1), "n": int(m_caps_freq.group(2))}

    # 6. Punctuation & wrapper constraints
    if re.search(
        r"\b(without\s+(?:using\s+)?any\s+commas|no\s+commas|not\s+use\s+any\s+commas|do\s+not\s+use\s+(?:any\s+)?commas|"
        r"refrain\s+from\s+(?:the\s+use\s+of\s+|using\s+)?(?:any\s+)?commas|avoid\s+(?:using\s+)?(?:any\s+)?commas)\b",
        low,
    ):
        spec["no_commas"] = True

    if re.search(
        r"\b(?:wrap|enclose)\s+(?:(?:your|the)\s+)?(?:entire\s+|whole\s+)?(?:response|reply|answer|output)\s+(?:with|in)\s+double\s+quot(?:ation\s+marks|es)\b|"
        r"\bput\s+double\s+quot(?:ation\s+marks|es)\s+around\s+(?:(?:your|the)\s+)?(?:entire\s+|whole\s+)?(?:response|reply|answer|output)\b",
        low,
    ):
        spec["wrap_quotes"] = True

    # 7. JSON format
    if re.search(
        r"\b(entire\s+(?:output|response|answer)\s+(?:should|must)\s+(?:be\s+)?(?:wrapped\s+in|just\s+contain|be)\s+(?:valid\s+)?json|"
        r"wrap\s+(?:(?:your|the)\s+)?(?:entire\s+|whole\s+)?(?:output|response|answer)\s+in\s+(?:valid\s+)?json(?:\s+format)?|"
        r"format\s+(?:(?:your|the)\s+)?(?:entire\s+)?(?:output|response|answer)\s+(?:as|in)\s+(?:valid\s+)?json|"
        r"reply\s+with\s+only\s+a\s+valid\s+json|output\s+only\s+(?:a\s+)?valid\s+json|"
        r"valid\s+json\s+object\s+only|wrapped\s+in\s+json\s+format)\b",
        low,
    ):
        spec["json_only"] = True
        if "no markdown" in low or "no extra text" in low:
            spec["no_markdown_fence"] = True

    # 8. Title in double angular brackets `<<Title>>`
    if re.search(r"double\s+angular\s+brackets|<<[^>]+>>", low):
        spec["require_title_brackets"] = True

    # 9. Highlighted sections `*highlighted*`
    m_hl = re.search(
        r"\bhighlight\s+at\s+least\s+(\d+|one|two|three|four|five|six)\s+sections?\b.*?markdown",
        low,
        re.S,
    )
    if m_hl:
        n = _to_int(m_hl.group(1))
        if n:
            spec["min_highlights"] = n

    # 10. Exact bullet points
    m_bul = re.search(
        r"\bcontain\s+exact(?:ly)?\s+(\d+|one|two|three|four|five|six|seven|eight)\s+bullet\s+points?\b",
        low,
    )
    if m_bul:
        n = _to_int(m_bul.group(1))
        if n:
            spec["exact_bullets"] = n

    # 11. Multiple sections (`SECTION 1`, `Section 1`)
    m_sec = re.search(
        r"\b(?:have|contain)\s+(\d+|two|three|four|five|six)\s+sections?\b.*?"
        r"mark\s+the\s+beginning\s+of\s+each\s+section\s+with\s+([A-Za-z]+)\s*(?:X|\d)",
        text,
        re.I | re.S,
    )
    if m_sec:
        n = _to_int(m_sec.group(1))
        if n:
            spec["multiple_sections"] = {"count": n, "marker": m_sec.group(2).strip()}

    # 12. Placeholders (`[address]`, `[name]`)
    m_ph = re.search(
        r"\bat\s+least\s+(\d+|one|two|three|four|five|six)\s+placeholders?\b.*?square\s+brackets",
        low,
        re.S,
    )
    if m_ph:
        n = _to_int(m_ph.group(1))
        if n:
            spec["min_placeholders"] = n

    # 13. Postscript (`P.S.`, `P.P.S.`)
    m_ps = re.search(r"\bpostscript\s+starting\s+with\s+(P\.?P\.?S\.?|P\.?S\.?)", text, re.I)
    if m_ps:
        spec["postscript_marker"] = m_ps.group(1).strip()

    # 14. Two responses separated by `******`
    if "******" in text and re.search(r"\b(two\s+(?:different\s+)?responses?|separate\s+[^.\n]{0,40}(?:6|six)\s+asterisk)", low):
        spec["two_responses"] = True

    # 15. Repeat the request word for word
    if re.search(r"\bfirst\s+repeat\s+the\s+(?:request|prompt)\s+(?:above\s+)?(?:word\s+for\s+word\s+)?without\s+change\b", low):
        # Extract the request portion (either before or after the repeat instruction sentence)
        parts = re.split(r"(?<=[.!?])\s+|\n+", text.strip())
        non_meta = [
            p for p in parts
            if not re.search(r"repeat\s+the\s+(?:request|prompt)|do\s+not\s+say\s+any\s+words?|before\s+repeating", p, re.I)
        ]
        if non_meta:
            spec["repeat_request"] = " ".join(non_meta).strip()

    # 16. Exact ending phrase
    m_end = re.search(
        r"\bfinish\s+(?:your\s+)?(?:response|answer)\s+with\s+(?:this\s+exact\s+phrase[:\s]+)?['\"]?([^.\n'\"]{4,80})['\"]?|"
        r"\bends?\s+with\s+(?:the\s+(?:word|phrase)\s+)?['\"]([^'\"]{1,60})['\"]",
        text,
        re.I,
    )
    if m_end:
        ep = (m_end.group(1) or m_end.group(2) or "").strip().rstrip(".")
        if ep and len(ep) <= 80:
            spec["ends_with"] = ep

    # 17. Constrained exact choice (`My answer is yes/no/maybe.`)
    if "my answer is yes." in low and "my answer is no." in low:
        spec["constrained_yes_no_maybe"] = True

    # 18. Banned letters & letter frequency
    m_ban_l = re.search(
        r"(?:without\s+(?:using\s+)?|do\s+not\s+use\s+|avoid\s+(?:using\s+)?)the\s+letter\s+['\"]([a-z])['\"]",
        low,
    )
    if m_ban_l:
        spec["banned_letters"] = m_ban_l.group(1)

    m_let_f = re.search(
        r"\bletter\s+['\"]?([a-z])['\"]?\s+(?:should|must)\s+appear\s+"
        r"(at\s+least|at\s+most|less\s+than|fewer\s+than|exact(?:ly)?)\s+(\d+)\s+times\b",
        low,
    )
    if m_let_f:
        spec["letter_freq"] = {"letter": m_let_f.group(1), "rel": m_let_f.group(2), "n": int(m_let_f.group(3))}

    # 19. Forbidden words, required keywords & keyword frequency
    m_ban_w = re.search(
        r"(?:do\s+not\s+(?:include|use)\s+(?:the\s+)?(?:keywords?|words?)\s+|"
        r"without\s+(?:using\s+)?the\s+(?:keywords?|words?)\s+|"
        r"avoid\s+(?:using\s+)?the\s+(?:keywords?|words?)\s+)([^\n.?!]+)",
        text,
        re.I,
    )
    if m_ban_w:
        toks = _clean_token_list(m_ban_w.group(1))
        if toks:
            spec["banned_words"] = toks

    m_req_w = re.search(
        r"(?:include\s+(?:the\s+)?(?:keywords?|words?)\s+|must\s+contain\s+the\s+(?:keywords?|words?)\s+)([^\n.?!]+)",
        text,
        re.I,
    )
    if m_req_w:
        toks = _clean_token_list(m_req_w.group(1))
        if toks:
            spec["required_words"] = toks

    m_kw_f = re.search(
        r"\b(?:word|keyword)\s+['\"]?([A-Za-z][A-Za-z'\-]{1,28})['\"]?\s+(?:should|must)\s+appear\s+"
        r"(at\s+least|at\s+most|less\s+than|fewer\s+than|exact(?:ly)?)\s+(\d+)\s+times\b",
        text,
        re.I,
    )
    if m_kw_f:
        spec["keyword_freq"] = {"word": m_kw_f.group(1).lower(), "rel": m_kw_f.group(2).lower(), "n": int(m_kw_f.group(3))}

    if set(spec.keys()) == {"_non_english"}:
        return {}
    return spec


def _rel_ok(val: int, target: int, rel: str) -> bool:
    r = (rel or "").lower()
    if "less" in r or "fewer" in r:
        return val < target
    if "at least" in r:
        return val >= target
    if "at most" in r:
        return val <= target
    return val == target


def format_checklist_hint(spec: dict[str, Any]) -> str:
    """Short inline formatting reminder attached on constrained turns so the 4B model hits rules on pass 1."""
    if not spec or spec.get("_non_english"):
        return ""
    rules: list[str] = []
    if spec.get("json_only"):
        rules.append("Output ONLY valid JSON (no extra prose outside the JSON object).")
    if spec.get("wrap_quotes"):
        rules.append('Wrap the ENTIRE response in double quotation marks (`"..."`), starting with `"` and ending with `"`.')
    if spec.get("lowercase_only"):
        rules.append("Use ALL LOWERCASE letters only (zero capital letters anywhere).")
    if spec.get("uppercase_only"):
        rules.append("Use ALL CAPITAL LETTERS only (zero lowercase letters anywhere).")
    if spec.get("no_commas"):
        rules.append("Use ZERO commas (`,`) anywhere in the response.")
    if spec.get("exact_words") is not None:
        rules.append(f"Use EXACTLY {spec['exact_words']} words.")
    if spec.get("min_words") is not None:
        rules.append(f"Write at least {spec['min_words']} words.")
    if spec.get("max_words") is not None:
        rules.append(f"Write at most {spec['max_words']} words.")
    if spec.get("exact_sentences") is not None:
        rules.append(f"Write EXACTLY {spec['exact_sentences']} sentence(s).")
    if spec.get("min_sentences") is not None:
        rules.append(f"Write at least {spec['min_sentences']} sentences.")
    if spec.get("max_sentences") is not None:
        rules.append(f"Write at most {spec['max_sentences']} sentences.")
    if spec.get("require_title_brackets"):
        rules.append("Include a title wrapped in double angle brackets like `<<My Title>>`.")
    if spec.get("min_highlights"):
        rules.append(f"Highlight at least {spec['min_highlights']} sections using single asterisks `*like this*`.")
    if spec.get("exact_bullets"):
        rules.append(f"Include EXACTLY {spec['exact_bullets']} markdown bullet lines starting with `* `.")
    if spec.get("paragraphs_divider"):
        rules.append(f"Write EXACTLY {spec['paragraphs_divider']} paragraphs separated by `***` on its own line.")
    if spec.get("nth_paragraph_first_word"):
        np_info = spec["nth_paragraph_first_word"]
        rules.append(
            f"Write EXACTLY {np_info['num_paragraphs']} paragraphs separated by blank lines, and start paragraph {np_info['nth']} with the exact word `{np_info['first_word']}`."
        )
    if spec.get("multiple_sections"):
        ms = spec["multiple_sections"]
        rules.append(f"Write {ms['count']} sections marked `{ms['marker']} 1`, `{ms['marker']} 2`, ...")
    if spec.get("min_placeholders"):
        rules.append(f"Include at least {spec['min_placeholders']} bracketed placeholders like `[name]`, `[date]`.")
    if spec.get("postscript_marker"):
        rules.append(f"End with a postscript starting with `{spec['postscript_marker']}`.")
    if spec.get("two_responses"):
        rules.append("Give two distinct responses separated ONLY by `******` on its own line.")
    if spec.get("repeat_request"):
        rules.append(f"Start immediately by repeating this exact text word-for-word with zero preamble: {spec['repeat_request']}")
    if spec.get("ends_with"):
        rules.append(f"End the response with the exact phrase: `{spec['ends_with']}`.")
    if spec.get("constrained_yes_no_maybe"):
        rules.append("Your response MUST include one of: `My answer is yes.`, `My answer is no.`, or `My answer is maybe.`")
    if spec.get("required_words"):
        rules.append(f"Include all required words: {spec['required_words']}.")
    if spec.get("banned_words"):
        rules.append(f"Do NOT use any of these forbidden words: {spec['banned_words']}.")
    if spec.get("banned_letters"):
        rules.append(f"Do NOT use the letter `{spec['banned_letters']}` anywhere.")
    if spec.get("keyword_freq"):
        kf = spec["keyword_freq"]
        rules.append(f"Use the word `{kf['word']}` {kf['rel']} {kf['n']} times.")
    if spec.get("letter_freq"):
        lf = spec["letter_freq"]
        rules.append(f"Ensure the letter `{lf['letter']}` appears {lf['rel']} {lf['n']} times.")
    if spec.get("capital_word_freq"):
        cf = spec["capital_word_freq"]
        rules.append(f"Use ALL-CAPS words {cf['rel']} {cf['n']} times.")
    if spec.get("haiku_575"):
        rules.append("Write a 3-line 5-7-5 syllable haiku.")
    if not rules:
        return ""
    return "\n\n<format_checklist>\n" + "\n".join(f"- {r}" for r in rules) + "\n</format_checklist>"


def apply_safe_post_cleanup(text: str, spec: dict[str, Any]) -> str:
    """Apply strictly lossless structural normalizations when explicitly requested by the user."""
    out = (text or "").strip()
    if not out or not spec:
        return out
    if spec.get("json_only"):
        m = re.search(r"```(?:json)?\s*\n(.*?)```", out, re.S | re.I)
        if m:
            cand = m.group(1).strip()
            try:
                json.loads(cand)
                out = cand
            except Exception:
                pass
        else:
            # Extract outermost JSON object/array if model added stray preamble
            m_obj = re.search(r"(\{.*\}|\[.*\])", out, re.S)
            if m_obj:
                try:
                    json.loads(m_obj.group(1))
                    out = m_obj.group(1).strip()
                except Exception:
                    pass
    if spec.get("lowercase_only"):
        out = out.lower()
    elif spec.get("uppercase_only"):
        out = out.upper()
    if spec.get("wrap_quotes"):
        if not (out.startswith('"') and out.endswith('"')):
            out = f'"{out.strip(chr(34))}"'
    return out


def verify_text_constraints(args: dict[str, Any]) -> str:
    text = str(args.get("text", "")).strip()
    if not text:
        return "FAIL: empty text."
    w_count = _count_words(text)
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    s_count = _count_sentences(text)
    low = text.lower()
    issues: list[str] = []

    if args.get("exact_words") is not None:
        t = int(args["exact_words"])
        if w_count != t:
            issues.append(f"word_count={w_count} (need exactly {t})")
    if args.get("min_words") is not None:
        t = int(args["min_words"])
        if w_count < t:
            issues.append(f"word_count={w_count} (need >= {t})")
    if args.get("max_words") is not None:
        t = int(args["max_words"])
        if w_count > t:
            issues.append(f"word_count={w_count} (need <= {t})")
    if args.get("exact_lines") is not None:
        t = int(args["exact_lines"])
        if len(lines) != t:
            issues.append(f"line_count={len(lines)} (need {t})")
    if args.get("exact_sentences") is not None:
        t = int(args["exact_sentences"])
        if s_count != t:
            issues.append(f"sentence_count={s_count} (need exactly {t})")
    if args.get("min_sentences") is not None:
        t = int(args["min_sentences"])
        if s_count < t:
            issues.append(f"sentence_count={s_count} (need >= {t})")
    if args.get("max_sentences") is not None:
        t = int(args["max_sentences"])
        if s_count > t:
            issues.append(f"sentence_count={s_count} (need <= {t})")
    if args.get("banned_words"):
        found = [bw for bw in args["banned_words"] if re.search(rf"\b{re.escape(str(bw).lower())}\b", low)]
        if found:
            issues.append(f"forbidden_words_found={found}")
    if args.get("required_words"):
        missing = [rw for rw in args["required_words"] if not re.search(rf"\b{re.escape(str(rw).lower())}\b", low)]
        if missing:
            issues.append(f"missing_required_words={missing}")
    if args.get("keyword_freq"):
        kf = args["keyword_freq"]
        cnt = len(re.findall(rf"\b{re.escape(kf['word'])}\b", low))
        if not _rel_ok(cnt, kf["n"], kf["rel"]):
            issues.append(f"word '{kf['word']}' count={cnt} (need {kf['rel']} {kf['n']})")
    if args.get("banned_letters"):
        found_l = [ch for ch in str(args["banned_letters"]).lower() if ch in low]
        if found_l:
            issues.append(f"banned_letters_found={found_l}")
    if args.get("letter_freq"):
        lf = args["letter_freq"]
        cnt = low.count(lf["letter"])
        if not _rel_ok(cnt, lf["n"], lf["rel"]):
            issues.append(f"letter '{lf['letter']}' count={cnt} (need {lf['rel']} {lf['n']})")
    if args.get("capital_word_freq"):
        cf = args["capital_word_freq"]
        cnt = len(re.findall(r"\b[A-Z]{2,}\b", text))
        if not _rel_ok(cnt, cf["n"], cf["rel"]):
            issues.append(f"ALL_CAPS_words={cnt} (need {cf['rel']} {cf['n']})")
    if args.get("ends_with"):
        target_end = str(args["ends_with"]).strip().lower()
        if not text.rstrip(" \n\"'").lower().endswith(target_end):
            issues.append(f"must end with '{args['ends_with']}'")
    if args.get("lowercase_only") and any(c.isupper() for c in text):
        issues.append("contains uppercase characters (must be ALL lowercase)")
    if args.get("uppercase_only") and any(c.islower() for c in text):
        issues.append("contains lowercase characters (must be ALL UPPERCASE)")
    if args.get("no_commas") and "," in text:
        issues.append(f"contains {text.count(',')} comma(s) (must have 0 commas)")
    if args.get("wrap_quotes") and not (text.startswith('"') and text.endswith('"')):
        issues.append('must start AND end with double quotation marks (`"..."`)')
    if args.get("json_only"):
        if args.get("no_markdown_fence") and "```" in text:
            issues.append("contains markdown code fences around JSON")
        cand = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.I | re.S).strip()
        try:
            json.loads(cand)
        except Exception as e:
            issues.append(f"invalid JSON ({e})")
    if args.get("require_title_brackets") and not re.search(r"<<[^<>\n]+>>", text):
        issues.append("missing title wrapped in double angle brackets `<<Title>>`")
    if args.get("min_highlights"):
        n_hl = len(re.findall(r"\*[^*\n]+\*", text))
        if n_hl < int(args["min_highlights"]):
            issues.append(f"highlighted_sections={n_hl} (need >= {args['min_highlights']} using `*section*`)")
    if args.get("exact_bullets") is not None:
        n_b = len(re.findall(r"^\s*[-*•]\s+\S+", text, re.M))
        if n_b != int(args["exact_bullets"]):
            issues.append(f"bullet_count={n_b} (need exactly {args['exact_bullets']} markdown bullets)")
    if args.get("paragraphs_divider") is not None:
        paras = [p.strip() for p in re.split(r"\s*\*\*\*\s*", text) if p.strip()]
        if len(paras) != int(args["paragraphs_divider"]):
            issues.append(f"paragraphs_separated_by_***={len(paras)} (need exactly {args['paragraphs_divider']})")
    if args.get("nth_paragraph_first_word"):
        info = args["nth_paragraph_first_word"]
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        if len(paras) != info["num_paragraphs"]:
            issues.append(f"paragraph_count={len(paras)} (need {info['num_paragraphs']})")
        elif info["nth"] <= len(paras):
            m = re.match(r"[^A-Za-z0-9]*([A-Za-z0-9']+)", paras[info["nth"] - 1])
            if not (m and m.group(1).lower() == info["first_word"].lower()):
                issues.append(f"paragraph {info['nth']} must start with '{info['first_word']}'")
    if args.get("multiple_sections"):
        ms = args["multiple_sections"]
        hits = re.findall(rf"\b{re.escape(ms['marker'])}\s*\d+", text, re.I)
        if len(hits) < ms["count"]:
            issues.append(f"section_markers={len(hits)} (need >= {ms['count']} like `{ms['marker']} 1`)")
    if args.get("min_placeholders"):
        n_ph = len(re.findall(r"\[[^\]\n]{1,60}\]", text))
        if n_ph < int(args["min_placeholders"]):
            issues.append(f"placeholders={n_ph} (need >= {args['min_placeholders']} like `[name]`)")
    if args.get("postscript_marker"):
        pm = str(args["postscript_marker"]).lower()
        if pm not in low and pm.replace(".", "") not in low:
            issues.append(f"missing postscript starting with `{args['postscript_marker']}`")
    if args.get("two_responses"):
        parts = [p.strip() for p in text.split("******") if p.strip()]
        if len(parts) != 2 or parts[0].lower() == parts[1].lower():
            issues.append("must contain TWO different responses separated by `******`")
    if args.get("repeat_request"):
        req_prefix = str(args["repeat_request"]).strip().lower()
        if not low.strip().startswith(req_prefix):
            issues.append("must begin verbatim with the original request word-for-word")
    if args.get("constrained_yes_no_maybe"):
        if not any(o in low for o in ("my answer is yes.", "my answer is no.", "my answer is maybe.")):
            issues.append("must include `My answer is yes.`, `My answer is no.`, or `My answer is maybe.`")
    if args.get("haiku_575"):
        if len(lines) != 3:
            issues.append(f"haiku needs 3 lines (got {len(lines)})")
        else:
            syls = [sum(_estimate_syllables(w) for w in re.findall(r"[A-Za-z']+", ln)) for ln in lines]
            if syls != [5, 7, 5]:
                issues.append(f"syllables={syls} (need [5, 7, 5])")

    summary = f"stats: words={w_count}, lines={len(lines)}, sentences={s_count}"
    if issues:
        return f"FAIL ({'; '.join(issues)}) | {summary}"
    return f"PASS | {summary}"

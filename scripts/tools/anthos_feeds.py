"""
anthos_feeds.py — Zero-API-key live tech & security feeds for Anthos.

Adapted from TushaeBXN/amy-companion (`feeds.py`) into pure Python stdlib
(zero external dependencies):
  - Hacker News (Firebase public JSON API: top, best, new, show, ask)
  - ArXiv (Atom API: ai, ml, cv, nlp, robotics, security/cs.CR, cloud/cs.DC, networking/cs.NI, or raw cs.XX)
  - GitHub Trending (per-<article class="Box-row"> parser so repo & description never drift)
  - Reddit hot RSS (LocalLLaMA, MachineLearning, netsec, cybersecurity, devops, programming, etc.)
  - Product Hunt daily feed (Atom <entry> with RSS <item> fallback)
"""
from __future__ import annotations

import html
import json
import re
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from typing import Optional

_UA_BROWSER = (
    "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
    "AppleWebKit/537.36 (KHTML, like Gecko) Chrome/120.0.0.0 Safari/537.36"
)
_UA_BOT = "Anthos/3.5 (local research assistant; +https://anthosintelligence.local)"
_ATOM_NS = "{http://www.w3.org/2005/Atom}"


def _http_get(url: str, timeout: int = 12, user_agent: str = _UA_BROWSER) -> str:
    req = urllib.request.Request(
        url,
        headers={
            "User-Agent": user_agent,
            "Accept": "application/json, application/atom+xml, application/rss+xml, text/html, */*",
        },
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read().decode("utf-8", errors="replace")


def _clean_text(s: str) -> str:
    return re.sub(r"\s+", " ", html.unescape(re.sub(r"<[^>]+>", " ", s or ""))).strip()


# ── Hacker News ───────────────────────────────────────────────────────────────

_HN_KINDS = {"top", "best", "new", "show", "ask"}


def hacker_news(limit: int = 8, kind: str = "top") -> str:
    """Stories from Hacker News right now. kind: top, best, new, show, ask."""
    kind_clean = (kind or "top").strip().lower()
    if kind_clean not in _HN_KINDS:
        kind_clean = "top"
    n = max(1, min(int(limit or 8), 15))
    ids = json.loads(_http_get(f"https://hacker-news.firebaseio.com/v0/{kind_clean}stories.json", timeout=10))[: n + 4]
    stories: list[str] = []
    for sid in ids:
        if len(stories) >= n:
            break
        try:
            item = json.loads(_http_get(f"https://hacker-news.firebaseio.com/v0/item/{sid}.json", timeout=5))
            if item and item.get("type") == "story" and item.get("title"):
                title = html.unescape(str(item["title"])).strip()
                score = item.get("score", 0)
                comments = item.get("descendants", 0)
                url = item.get("url") or f"https://news.ycombinator.com/item?id={sid}"
                stories.append(f"- {title} ({score} pts, {comments} comments) — {url}")
        except Exception:
            continue
    if not stories:
        return f"No Hacker News ({kind_clean}) stories found."
    return f"Hacker News ({kind_clean}):\n" + "\n".join(stories)


# ── ArXiv ─────────────────────────────────────────────────────────────────────

_ARXIV_CATS = {
    "ai": "cs.AI",
    "ml": "cs.LG",
    "cv": "cs.CV",
    "nlp": "cs.CL",
    "robotics": "cs.RO",
    "security": "cs.CR",
    "cybersecurity": "cs.CR",
    "crypto": "cs.CR",
    "cryptography": "cs.CR",
    "cloud": "cs.DC",
    "distributed": "cs.DC",
    "networking": "cs.NI",
    "systems": "cs.OS",
    "se": "cs.SE",
    "software": "cs.SE",
}


def arxiv_papers(category: str = "ai", limit: int = 6) -> str:
    """Latest ArXiv papers in a category (ai, ml, cv, nlp, robotics, security, cloud, networking, or raw cs.XX)."""
    raw_cat = (category or "ai").strip()
    cat = _ARXIV_CATS.get(raw_cat.lower(), raw_cat if re.fullmatch(r"[a-zA-Z\-]+(?:\.[a-zA-Z\-]+)?", raw_cat) else "cs.AI")
    n = max(1, min(int(limit or 6), 12))
    url = (
        "https://export.arxiv.org/api/query?"
        + urllib.parse.urlencode({
            "search_query": f"cat:{cat}",
            "sortBy": "submittedDate",
            "sortOrder": "descending",
            "max_results": n,
        })
    )
    xml_text = _http_get(url, timeout=15)
    root = ET.fromstring(xml_text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    papers: list[str] = []
    for entry in root.findall("a:entry", ns)[:n]:
        title = _clean_text(entry.findtext("a:title", "", ns))
        summary = _clean_text(entry.findtext("a:summary", "", ns))[:220]
        published = (entry.findtext("a:published", "", ns) or "")[:10]
        link = (entry.findtext("a:id", "", ns) or "").strip()
        if title:
            date_tag = f" [{published}]" if published else ""
            papers.append(f"- {title}{date_tag}\n  {summary}...\n  {link}")
    if not papers:
        return f"No ArXiv papers found for {cat}."
    return f"ArXiv latest ({cat}):\n" + "\n\n".join(papers)


# ── GitHub Trending ───────────────────────────────────────────────────────────

def github_trending(language: str = "", since: str = "daily", limit: int = 8) -> str:
    """Trending repos on GitHub (reads per-<article class='Box-row'> so repo and description never drift)."""
    lang_clean = re.sub(r"[^a-zA-Z0-9#+\-]", "", (language or "").strip().lower())
    since_clean = since.strip().lower() if since and since.strip().lower() in {"daily", "weekly", "monthly"} else "daily"
    n = max(1, min(int(limit or 8), 15))
    url = "https://github.com/trending"
    if lang_clean:
        url += f"/{urllib.parse.quote(lang_clean)}"
    url += f"?since={since_clean}"
    page = _http_get(url, timeout=15)
    lines: list[str] = []
    for block in re.findall(r"<article[^>]*Box-row.*?</article>", page, re.DOTALL):
        repo = re.search(r'<h2[^>]*>\s*<a[^>]*href="/([^"/]+/[^"/]+)"', block, re.DOTALL)
        if not repo:
            continue
        desc_m = re.search(r'<p class="[^"]*col-9[^"]*"[^>]*>(.*?)</p>', block, re.DOTALL)
        desc = _clean_text(desc_m.group(1))[:140] if desc_m else ""
        stars_m = re.search(r"([\d,]+)\s+stars\s+(?:today|this week|this month)", block, re.I)
        stars_tag = f" ({stars_m.group(1)} stars {since_clean})" if stars_m else ""
        repo_slug = repo.group(1).strip()
        lines.append(f"- https://github.com/{repo_slug}{stars_tag}" + (f" — {desc}" if desc else ""))
        if len(lines) >= n:
            break
    if not lines:
        return f"No GitHub Trending repos found (language={lang_clean or 'all'}, since={since_clean})."
    label = f"{lang_clean}, {since_clean}" if lang_clean else since_clean
    return f"GitHub Trending ({label}):\n" + "\n".join(lines)


# ── Reddit ────────────────────────────────────────────────────────────────────

_SUBS = {
    "localllama": "LocalLLaMA",
    "machinelearning": "MachineLearning",
    "artificial": "artificial",
    "singularity": "singularity",
    "programming": "programming",
    "python": "Python",
    "netsec": "netsec",
    "cybersecurity": "cybersecurity",
    "devops": "devops",
    "kubernetes": "kubernetes",
    "aws": "aws",
    "selfhosted": "selfhosted",
    "indiehackers": "indiehackers",
    "entrepreneur": "Entrepreneur",
}


def reddit_hot(subreddit: str = "localllama", limit: int = 8) -> str:
    """Hot posts from a public subreddit via Atom RSS."""
    raw = re.sub(r"^/?r/", "", (subreddit or "localllama").strip(), flags=re.I)
    sub = _SUBS.get(raw.lower(), re.sub(r"[^A-Za-z0-9_]", "", raw) or "LocalLLaMA")
    n = max(1, min(int(limit or 8), 15))
    xml_text = _http_get(
        f"https://www.reddit.com/r/{sub}/hot.rss?limit={n}",
        timeout=10,
        user_agent=_UA_BOT,
    )
    root = ET.fromstring(xml_text)
    ns = {"a": "http://www.w3.org/2005/Atom"}
    lines: list[str] = []
    for entry in root.findall("a:entry", ns)[:n]:
        title = _clean_text(entry.findtext("a:title", "", ns))
        link_el = entry.find("a:link", ns)
        link = (link_el.get("href", "") if link_el is not None else "").strip()
        if title:
            lines.append(f"- {title} — {link}")
    if not lines:
        return f"No hot posts found on r/{sub}."
    return f"Reddit r/{sub} (hot):\n" + "\n".join(lines)


# ── Product Hunt ──────────────────────────────────────────────────────────────

def product_hunt_today(limit: int = 8) -> str:
    """Today's top products on Product Hunt (Atom <entry> with RSS <item> fallback)."""
    n = max(1, min(int(limit or 8), 12))
    xml_text = _http_get("https://www.producthunt.com/feed", timeout=10)
    root = ET.fromstring(xml_text)
    lines: list[str] = []
    for entry in root.findall(f".//{_ATOM_NS}entry")[:n]:
        title = _clean_text(entry.findtext(f"{_ATOM_NS}title") or "")
        link_el = entry.find(f"{_ATOM_NS}link[@rel='alternate']")
        link = (link_el.get("href") if link_el is not None else "").strip()
        raw_html = entry.findtext(f"{_ATOM_NS}content") or entry.findtext(f"{_ATOM_NS}summary") or ""
        desc = re.sub(r"\s*Discussion \| Link$", "", _clean_text(raw_html))[:130]
        if title:
            lines.append(f"- {title}: {desc} — {link}" if desc else f"- {title} — {link}")
    if not lines:
        for item in root.findall(".//item")[:n]:
            title = _clean_text(item.findtext("title", ""))
            link = (item.findtext("link", "") or "").strip()
            desc = _clean_text(item.findtext("description", ""))[:130]
            if title:
                lines.append(f"- {title}: {desc} — {link}" if desc else f"- {title} — {link}")
    if not lines:
        return "No Product Hunt entries found."
    return "Product Hunt (today):\n" + "\n".join(lines[:n])


# ── Unified Dispatcher & Auto-Trigger Helper ──────────────────────────────────

def run_live_feed(source: str, topic: str = "", limit: int = 8) -> str:
    """Fetch a live public feed by source name ('hn', 'arxiv', 'github', 'reddit', 'producthunt')."""
    src = (source or "").strip().lower().replace("-", "").replace("_", "").replace(" ", "")
    try:
        if src in ("hn", "hackernews", "ycombinator"):
            return hacker_news(limit=limit, kind=topic or "top")
        if src in ("arxiv", "papers"):
            return arxiv_papers(category=topic or "ai", limit=min(int(limit or 6), 8))
        if src in ("github", "gh", "githubtrending"):
            since = "daily"
            lang = topic or ""
            for period in ("weekly", "monthly", "daily"):
                if period in lang.lower():
                    since = period
                    lang = re.sub(rf"\b{period}\b", "", lang, flags=re.I).strip()
            return github_trending(language=lang, since=since, limit=limit)
        if src in ("reddit", "subreddit"):
            return reddit_hot(subreddit=topic or "localllama", limit=limit)
        if src in ("producthunt", "ph"):
            return product_hunt_today(limit=limit)
        return (
            f"Error: unknown live_feeds source '{source}'. "
            "Use one of: hn, arxiv, github, reddit, producthunt."
        )
    except Exception as e:
        return f"Error fetching live feed '{source}' ({topic or 'default'}): {e}"


_LIVE_FEED_LANGS = ("python", "rust", "typescript", "javascript", "go", "c++", "java", "swift", "shell")


def detect_live_feed_request(user_text: str) -> Optional[tuple[str, str]]:
    """Detect explicit requests for HN / ArXiv / GitHub Trending / Reddit / Product Hunt.

    Returns `(source, topic)` or `None` when the prompt isn't asking for a live feed.
    """
    low = user_text.lower()

    if re.search(r"\b(hacker\s*news|show\s+hn|ask\s+hn|hn\s+(?:front\s*page|top|best|new))\b", low):
        if "show hn" in low:
            return ("hn", "show")
        if "ask hn" in low:
            return ("hn", "ask")
        if re.search(r"\bbest\b", low):
            return ("hn", "best")
        if re.search(r"\bnewest\b|\bnew stories\b", low):
            return ("hn", "new")
        return ("hn", "top")

    if re.search(r"\barxiv\b", low):
        raw_cat = re.search(r"\b(cs\.[a-z]{2}|stat\.ml|math\.[a-z]{2})\b", user_text, re.I)
        if raw_cat:
            return ("arxiv", raw_cat.group(1))
        for kw in ("cybersecurity", "security", "crypto", "robotics", "nlp", "cv", "ml", "cloud", "networking", "systems", "ai"):
            if re.search(rf"\b{kw}\b", low):
                return ("arxiv", kw)
        return ("arxiv", "ai")

    if re.search(r"\b(github\s+trending|trending\s+(?:on\s+)?github|trending\s+(?:github\s+)?repos)\b", low):
        lang = ""
        for cand in _LIVE_FEED_LANGS:
            if re.search(rf"(?<![a-z0-9]){re.escape(cand)}(?![a-z0-9])", low):
                lang = cand
                break
        since = "weekly" if "weekly" in low or "this week" in low else ("monthly" if "monthly" in low or "this month" in low else "daily")
        topic = f"{lang} {since}".strip() if since != "daily" else lang
        return ("github", topic)

    sub_m = re.search(r"(?<![a-z0-9_])/?r/([a-zA-Z0-9_]{2,25})\b", user_text)
    if sub_m:
        return ("reddit", sub_m.group(1))
    if re.search(r"\breddit\b", low) and re.search(r"\b(hot|top|posts?|trending|latest|right now|today)\b", low):
        for kw in ("localllama", "machinelearning", "netsec", "cybersecurity", "devops", "kubernetes", "programming", "python", "selfhosted"):
            if kw in low:
                return ("reddit", kw)
        return ("reddit", "localllama")

    if re.search(r"\bproduct\s*hunt\b", low):
        return ("producthunt", "")

    return None

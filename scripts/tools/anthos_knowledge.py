#!/usr/bin/env python3
"""
anthos_knowledge.py — Hybrid SQLite FTS5 (BM25) + Vector (nomic-embed-text) RAG for Anthos.

Upgraded from flat JSON caching to SQLite WAL + FTS5 + binary float32 embedding blobs
(adapted from TushaeBXN/amy-companion `self_rag.py`), with:
  - Zero external vector DBs (pure stdlib sqlite3/struct + optional numpy fast-path)
  - Automatic mtime/size incremental sync over `knowledge/` and `~/ai-knowledge/world/`
    (strictly excluding any `reflections/` directory)
  - Support for `pinned=True` ingested sources (e.g. streamed PDF books whose raw files
    are deleted after indexing to save SSD space)
  - Instant FTS5 BM25 fallback whenever Ollama embeddings are busy or offline
  - Fast FTS5-backed `contains_fragment()` for `anthos_quote_check`
"""
from __future__ import annotations

import hashlib
import json
import math
import re
import shutil
import sqlite3
import struct
import subprocess
import threading
import time
import urllib.request
from pathlib import Path
from typing import Any, Callable

try:
    import numpy as np  # type: ignore
except ImportError:
    np = None  # Pure-Python fallback

KB_STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "what", "how", "does", "are", "was",
    "were", "into", "about", "your", "have", "they", "their", "them", "will", "would", "could",
    "should", "there", "where", "when", "which", "explain", "list", "tell", "give", "make",
    "work", "works", "than", "then", "also", "more", "some", "many", "most", "very", "just",
    "like", "check", "know", "really", "actually", "please", "can", "you", "did",
}

KB_TRIGGER_RE = re.compile(
    r"\b(plh-?f|zero-?suffering|universal basic services|\bubs\b|ecological resource credits|\bercs?\b|"
    r"resource-?based economy|tri-?cameral|ombudsman|kpi-?\d|accountability metrics|track\s+[ab]\b|"
    r"physical oracle|partition-?claim|engram|fair housing|title\s+vii|eeoc|maternal mortality|"
    r"maternal health|medicaid|snap\s+benefits|eviction|housing voucher|section\s+8|tanf|charter|manifesto|"
    r"2025|2026|current\s+president|president\s+of\s+the\s+united\s+states|mid\s*-?\s*term|mid\s+tuen|"
    r"reciprocal\s+tariff|deepseek|gpt-?5|roman\s+space\s+telescope|tianwen|muldoon|kyber\s+galaxy|"
    r"trainium|greenlight|amazon\s+ergo|re:invent|waic|shanghai.*artificial\s+intelligence|"
    r"olympic\s+esports|duplantis|lando\s+norris|club\s+world\s+cup|nba\s+finals|serbian\s+military|"
    r"strait\s+of\s+hormuz|yair\s+lapid|callais|spanberger|sherrill|mamdani|milano\s+cortina|"
    r"alpha\s+magnetic\s+spectrometer|iaea|federal\s+reserve|gold\s+prices?|israel\s+and\s+hamas|mark\s+carney|"
    r"g20\s+miami|g20\s+summit|world\s+news|today'?s\s+(?:news|headlines)|latest\s+(?:ai|tech|science|space|geopolitics|startups))\b",
    re.I,
)

_FTS_TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")
_SKIP_DIRS = {".git", "venv", ".venv", "node_modules", "__pycache__", ".pytest_cache", "reflections"}


def _pack_vec(vec: list[float]) -> bytes:
    return struct.pack(f"<{len(vec)}f", *vec)


def _unpack_vec(blob: bytes) -> list[float]:
    n = len(blob) // 4
    return list(struct.unpack(f"<{n}f", blob))


def _fts_query(raw: str, max_terms: int = 12) -> str:
    tokens = _FTS_TOKEN_RE.findall(raw or "")
    seen: set[str] = set()
    kept: list[str] = []
    for tok in tokens:
        tl = tok.lower()
        if len(tl) < 2 or tl in KB_STOPWORDS or tl in seen:
            continue
        seen.add(tl)
        kept.append(f'"{tl}"')
        if len(kept) >= max_terms:
            break
    if not kept:
        # Fallback if every token was a stopword
        for tok in tokens:
            tl = tok.lower()
            if len(tl) >= 2 and tl not in seen:
                seen.add(tl)
                kept.append(f'"{tl}"')
                if len(kept) >= max_terms:
                    break
    return " OR ".join(kept)


def _extract_text(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in (".md", ".txt", ".rst"):
        return path.read_text(encoding="utf-8", errors="replace")
    if ext == ".pdf":
        pdftotext = shutil.which("pdftotext") or "/opt/homebrew/bin/pdftotext"
        if Path(pdftotext).exists():
            proc = subprocess.run(
                [pdftotext, "-layout", str(path), "-"],
                capture_output=True,
                text=True,
                timeout=60,
            )
            if proc.returncode == 0 and proc.stdout.strip():
                return proc.stdout
        try:
            from pypdf import PdfReader  # type: ignore

            reader = PdfReader(str(path))
            return "\x0c".join((p.extract_text() or "") for p in reader.pages)
        except Exception:
            return ""
    return ""


def _chunk_document(path: Path | str, text: str) -> list[dict[str, str]]:
    p = Path(path)
    chunks: list[dict[str, str]] = []
    if p.suffix.lower() == ".md":
        sections = re.split(r"\n(?=#{1,4}\s)", text)
        for idx, sec in enumerate(sections):
            sec = sec.strip()
            lines = [ln for ln in sec.splitlines() if ln.strip() and ln.strip() != "---"]
            if len(lines) < 2 or len(sec) < 90:
                continue
            first = sec.splitlines()[0].strip()
            heading = re.sub(r"^#+\s*", "", first).replace("**", "").replace("\\.", ".").strip()[:90]
            if not heading:
                heading = f"Section {idx + 1}"
            if len(sec) <= 1200:
                chunks.append({"file": p.name, "section": heading, "text": sec})
            else:
                step = 1000
                for off in range(0, len(sec), step):
                    part = sec[off : off + 1180].strip()
                    if len(part) >= 60:
                        part_label = heading if off == 0 else f"{heading} (part {off // step + 1})"
                        chunks.append({"file": p.name, "section": part_label, "text": part})
    else:
        pages = text.split("\x0c")
        for pno, page in enumerate(pages, start=1):
            page = re.sub(r"[ \t]{3,}", "  ", page)
            page = re.sub(r"\n{3,}", "\n\n", page).strip()
            if len(page) < 80:
                continue
            # Skip table-of-contents / index pages dominated by dot leaders or sparse digits
            if page.count("....") >= 4 or (sum(c.isalpha() for c in page) / max(len(page), 1)) < 0.45:
                continue
            step = 1000
            for off in range(0, len(page), step):
                part = page[off : off + 1200].strip()
                if len(part) >= 80:
                    sec_label = f"Page {pno}" if len(pages) > 1 else f"Part {off // step + 1}"
                    chunks.append({"file": p.name, "section": sec_label, "text": part})
    return chunks


class KnowledgeBase:
    """SQLite FTS5 (BM25) + Vector (nomic-embed-text) hybrid RAG over local docs & ingested books."""

    def __init__(
        self,
        roots: list[Path],
        ollama_url: str = "http://127.0.0.1:11434",
        embed_model: str = "nomic-embed-text:latest",
        cache_path: Path | None = None,
        db_path: Path | None = None,
    ) -> None:
        self.roots = [Path(r).resolve() for r in roots]
        self.url = ollama_url.rstrip("/")
        self.embed_model = embed_model
        # Accept either db_path or legacy cache_path; default to ~/.anthos_kb.db
        if db_path is not None:
            self.db_path = Path(db_path)
        elif cache_path is not None and str(cache_path).endswith(".db"):
            self.db_path = Path(cache_path)
        else:
            self.db_path = Path.home() / ".anthos_kb.db"
        self.legacy_json_path = (
            Path(cache_path)
            if (cache_path is not None and str(cache_path).endswith(".json"))
            else (Path.home() / ".anthos_kb_index.json")
        )
        self._lock = threading.Lock()
        self._db_rev = 0
        self._vec_cache_rev = (-1, -1)
        self._vec_ids: list[int] = []
        self._vec_paths: list[str] = []
        self._vec_mat: Any = None  # numpy (N, D) float32 normalized OR list[list[float]]
        self._legacy_seed: dict[str, dict[str, Any]] | None = None
        self._init_db()
        self._maybe_load_legacy_seed()

    def _conn(self) -> sqlite3.Connection:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(self.db_path), timeout=20)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._conn() as conn:
            conn.execute("PRAGMA journal_mode=WAL")
            conn.execute("PRAGMA synchronous=NORMAL")
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS sources (
                    path        TEXT PRIMARY KEY,
                    label       TEXT NOT NULL,
                    sig         TEXT NOT NULL DEFAULT '',
                    sha256      TEXT NOT NULL DEFAULT '',
                    chunk_count INTEGER NOT NULL DEFAULT 0,
                    indexed_at  TEXT NOT NULL,
                    pinned      INTEGER NOT NULL DEFAULT 0,
                    tags        TEXT NOT NULL DEFAULT ''
                )
                """
            )
            conn.execute(
                """
                CREATE TABLE IF NOT EXISTS chunks (
                    id          INTEGER PRIMARY KEY AUTOINCREMENT,
                    source_path TEXT NOT NULL,
                    file_name   TEXT NOT NULL,
                    section     TEXT NOT NULL,
                    chunk_idx   INTEGER NOT NULL,
                    text        TEXT NOT NULL,
                    emb         BLOB
                )
                """
            )
            conn.execute("CREATE INDEX IF NOT EXISTS idx_chunks_source ON chunks(source_path)")
            conn.execute(
                """
                CREATE VIRTUAL TABLE IF NOT EXISTS chunks_fts USING fts5(
                    text,
                    section,
                    file_name,
                    source_path UNINDEXED,
                    chunk_id UNINDEXED
                )
                """
            )
            conn.commit()

    def _maybe_load_legacy_seed(self) -> None:
        """If DB is empty and legacy JSON cache exists, keep it in memory once to avoid re-embedding unchanged files."""
        if not self.legacy_json_path.exists():
            return
        try:
            with self._conn() as conn:
                cnt = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            if cnt > 0:
                return
            data = json.loads(self.legacy_json_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("files"), dict):
                self._legacy_seed = data["files"]
        except Exception:
            self._legacy_seed = None

    def _embed(self, text: str) -> list[float] | None:
        try:
            req = urllib.request.Request(
                f"{self.url}/api/embeddings",
                data=json.dumps({"model": self.embed_model, "prompt": text[:2000]}).encode("utf-8"),
                headers={"Content-Type": "application/json"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=15) as resp:
                data = json.loads(resp.read().decode("utf-8"))
                emb = data.get("embedding")
                return emb if isinstance(emb, list) and emb else None
        except Exception:
            return None

    def _embed_batch(self, texts: list[str], batch_size: int = 32) -> list[list[float] | None]:
        """Batch embed via Ollama /api/embed (~10x faster for multi-page PDF books) with per-item fallback."""
        out: list[list[float] | None] = []
        for i in range(0, len(texts), batch_size):
            batch = [t[:2000] for t in texts[i : i + batch_size]]
            try:
                req = urllib.request.Request(
                    f"{self.url}/api/embed",
                    data=json.dumps({"model": self.embed_model, "input": batch}).encode("utf-8"),
                    headers={"Content-Type": "application/json"},
                    method="POST",
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    data = json.loads(resp.read().decode("utf-8"))
                    embs = data.get("embeddings")
                    if isinstance(embs, list) and len(embs) == len(batch):
                        out.extend(embs)
                        continue
            except Exception:
                pass
            # Fallback to single-item embedding if batch endpoint fails on an odd chunk
            for t in batch:
                out.append(self._embed(t))
        return out

    @staticmethod
    def _cos(a: list[float], b: list[float]) -> float:
        dot = sum(x * y for x, y in zip(a, b))
        na = math.sqrt(sum(x * x for x in a)) or 1e-9
        nb = math.sqrt(sum(y * y for y in b)) or 1e-9
        return dot / (na * nb)

    def _upsert_source_chunks(
        self,
        conn: sqlite3.Connection,
        source_key: str,
        label: str,
        sig: str,
        sha256_hex: str,
        chunks: list[dict[str, Any]],
        pinned: bool = False,
        tags: str = "",
    ) -> int:
        conn.execute("DELETE FROM chunks WHERE source_path = ?", (source_key,))
        conn.execute("DELETE FROM chunks_fts WHERE source_path = ?", (source_key,))
        embedded = 0
        for idx, ch in enumerate(chunks):
            emb = ch.get("emb")
            blob = _pack_vec(emb) if isinstance(emb, list) and emb else None
            if blob is not None:
                embedded += 1
            cur = conn.execute(
                "INSERT INTO chunks (source_path, file_name, section, chunk_idx, text, emb) VALUES (?,?,?,?,?,?)",
                (source_key, ch["file"], ch["section"], idx, ch["text"], blob),
            )
            conn.execute(
                "INSERT INTO chunks_fts (text, section, file_name, source_path, chunk_id) VALUES (?,?,?,?,?)",
                (ch["text"], ch["section"], ch["file"], source_key, cur.lastrowid),
            )
        conn.execute(
            """
            INSERT INTO sources (path, label, sig, sha256, chunk_count, indexed_at, pinned, tags)
            VALUES (?,?,?,?,?,?,?,?)
            ON CONFLICT(path) DO UPDATE SET
                label=excluded.label,
                sig=excluded.sig,
                sha256=excluded.sha256,
                chunk_count=excluded.chunk_count,
                indexed_at=excluded.indexed_at,
                pinned=excluded.pinned,
                tags=excluded.tags
            """,
            (
                source_key,
                label,
                sig,
                sha256_hex,
                len(chunks),
                time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
                int(bool(pinned)),
                tags.strip(),
            ),
        )
        return embedded

    def ingest_document(
        self,
        source_key: str,
        file_name: str,
        text: str,
        tags: str = "",
        pinned: bool = True,
        embed: bool = True,
        max_chunks: int = 0,
    ) -> dict[str, Any]:
        """Ingest a standalone document (e.g. a streamed PDF book) into SQLite FTS5 + vectors."""
        sha = hashlib.sha256((text or "").encode("utf-8", errors="replace")).hexdigest()
        with self._lock, self._conn() as conn:
            existing = conn.execute(
                "SELECT sha256, chunk_count FROM sources WHERE path = ?", (source_key,)
            ).fetchone()
            if existing and existing["sha256"] == sha:
                return {"status": "unchanged", "chunks": existing["chunk_count"], "source": source_key}

        chunks = _chunk_document(file_name, text)
        if not chunks:
            return {"status": "empty", "chunks": 0, "source": source_key}
        if max_chunks > 0 and len(chunks) > max_chunks:
            # Evenly sample across the full book if it exceeds max_chunks so later chapters aren't cut off
            step = len(chunks) / max_chunks
            chunks = [chunks[int(i * step)] for i in range(max_chunks)]

        if embed:
            prompts = [f"{ch['file']} | {ch['section']}\n{ch['text']}" for ch in chunks]
            embs = self._embed_batch(prompts, batch_size=32)
            for ch, emb in zip(chunks, embs):
                ch["emb"] = emb

        with self._lock, self._conn() as conn:
            embedded = self._upsert_source_chunks(
                conn,
                source_key=source_key,
                label=file_name,
                sig=f"sha:{sha[:16]}",
                sha256_hex=sha,
                chunks=chunks,
                pinned=pinned,
                tags=tags,
            )
            conn.commit()
            self._db_rev += 1
        return {"status": "indexed", "chunks": len(chunks), "embedded": embedded, "source": source_key}

    def sync(self, embed_new: bool = True, return_chunks: bool = True) -> list[dict[str, Any]]:
        """Discover watched .md/.txt/.pdf files across roots and incrementally update SQLite FTS5 + vectors."""
        seen: set[Path] = set()
        active_keys: set[str] = set()
        dirty = False

        with self._lock, self._conn() as conn:
            existing_rows = {
                r["path"]: dict(r)
                for r in conn.execute("SELECT path, sig, chunk_count, pinned FROM sources").fetchall()
            }
            embedded_counts = {
                r["source_path"]: int(r["n"])
                for r in conn.execute(
                    "SELECT source_path, COUNT(*) AS n FROM chunks WHERE emb IS NOT NULL GROUP BY source_path"
                ).fetchall()
            }

            for root in self.roots:
                if not root.exists():
                    continue
                for fp in sorted(root.rglob("*")):
                    if not fp.is_file() or fp.suffix.lower() not in (".md", ".txt", ".pdf"):
                        continue
                    if any(part in _SKIP_DIRS for part in fp.parts):
                        continue
                    rp = fp.resolve()
                    if rp in seen:
                        continue
                    seen.add(rp)
                    key = str(rp)
                    active_keys.add(key)
                    st = rp.stat()
                    sig = f"{int(st.st_mtime)}:{st.st_size}"
                    row = existing_rows.get(key)
                    has_embs = embedded_counts.get(key, 0) > 0
                    needs_update = (
                        row is None
                        or row.get("sig") != sig
                        or (embed_new and row.get("chunk_count", 0) > 0 and not has_embs)
                    )
                    if not needs_update:
                        continue

                    # Fast bootstrap from legacy JSON cache if signature matches verbatim
                    seeded = None
                    if self._legacy_seed and key in self._legacy_seed:
                        cand = self._legacy_seed[key]
                        if cand.get("sig") == sig and isinstance(cand.get("chunks"), list):
                            seeded = cand["chunks"]

                    if seeded is not None:
                        chunks = [
                            {
                                "file": ch.get("file", rp.name),
                                "section": ch.get("section", "Section"),
                                "text": ch.get("text", ""),
                                "emb": ch.get("emb"),
                            }
                            for ch in seeded
                            if ch.get("text")
                        ]
                        if embed_new:
                            for ch in chunks:
                                if not ch.get("emb"):
                                    ch["emb"] = self._embed(f"{ch['file']} | {ch['section']}\n{ch['text']}")
                        sha = hashlib.sha256(sig.encode("utf-8")).hexdigest()
                    else:
                        text = _extract_text(rp)
                        sha = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()
                        chunks = _chunk_document(rp, text)
                        if embed_new:
                            for ch in chunks:
                                ch["emb"] = self._embed(f"{ch['file']} | {ch['section']}\n{ch['text']}")

                    tag = "world" if ("ai-knowledge" in rp.parts and "world" in rp.parts) else "local"
                    self._upsert_source_chunks(
                        conn,
                        source_key=key,
                        label=rp.name,
                        sig=sig,
                        sha256_hex=sha,
                        chunks=chunks,
                        pinned=False,
                        tags=tag,
                    )
                    dirty = True

            # Prune deleted watched files (never prune pinned ingested books/notes)
            for path_key, info in existing_rows.items():
                if not info.get("pinned") and path_key not in active_keys:
                    conn.execute("DELETE FROM chunks WHERE source_path = ?", (path_key,))
                    conn.execute("DELETE FROM chunks_fts WHERE source_path = ?", (path_key,))
                    conn.execute("DELETE FROM sources WHERE path = ?", (path_key,))
                    dirty = True

            if dirty:
                conn.commit()
                self._db_rev += 1
            self._legacy_seed = None

            if not return_chunks:
                return []

            rows = conn.execute(
                "SELECT file_name, section, text FROM chunks ORDER BY source_path, chunk_idx"
            ).fetchall()
            return [{"file": r["file_name"], "section": r["section"], "text": r["text"]} for r in rows]

    def _ensure_vec_cache(self, conn: sqlite3.Connection) -> None:
        dv = int(conn.execute("PRAGMA data_version").fetchone()[0])
        cache_key = (self._db_rev, dv)
        if self._vec_cache_rev == cache_key:
            return
        rows = conn.execute("SELECT id, source_path, emb FROM chunks WHERE emb IS NOT NULL ORDER BY id").fetchall()
        ids: list[int] = []
        paths: list[str] = []
        vecs: list[Any] = []
        dim: int | None = None
        for r in rows:
            blob = r["emb"]
            if not blob:
                continue
            n = len(blob) // 4
            if dim is None:
                dim = n
            elif n != dim:
                continue
            ids.append(int(r["id"]))
            paths.append(str(r["source_path"]))
            if np is not None:
                vecs.append(np.frombuffer(blob, dtype="<f4"))
            else:
                vecs.append(_unpack_vec(blob))

        self._vec_ids = ids
        self._vec_paths = paths
        if np is not None and vecs:
            mat = np.vstack(vecs).astype(np.float32, copy=False)
            norms = np.linalg.norm(mat, axis=1, keepdims=True) + 1e-9
            self._vec_mat = mat / norms
        else:
            self._vec_mat = vecs
        self._vec_cache_rev = cache_key

    def contains_fragment(self, norm_frag: str, normalize_fn: Callable[[str], str]) -> bool:
        """Fast FTS5-prefiltered substring check for quote_check (O(1) even with thousands of book chunks)."""
        if not norm_frag:
            return False
        words = sorted(
            {w for w in _FTS_TOKEN_RE.findall(norm_frag) if len(w) >= 4 and w not in KB_STOPWORDS},
            key=len,
            reverse=True,
        )[:4]
        with self._conn() as conn:
            if words:
                fts_q = " AND ".join(f'"{w}"' for w in words[:3])
                try:
                    rows = conn.execute(
                        "SELECT c.text FROM chunks_fts f JOIN chunks c ON c.id = f.chunk_id "
                        "WHERE chunks_fts MATCH ? LIMIT 40",
                        (fts_q,),
                    ).fetchall()
                    if any(norm_frag in normalize_fn(r["text"]) for r in rows):
                        return True
                except sqlite3.OperationalError:
                    pass
                # Relaxed OR fallback in case one word was hyphenated differently
                fts_or = " OR ".join(f'"{w}"' for w in words[:4])
                try:
                    rows = conn.execute(
                        "SELECT c.text FROM chunks_fts f JOIN chunks c ON c.id = f.chunk_id "
                        "WHERE chunks_fts MATCH ? ORDER BY bm25(chunks_fts) LIMIT 60",
                        (fts_or,),
                    ).fetchall()
                    return any(norm_frag in normalize_fn(r["text"]) for r in rows)
                except sqlite3.OperationalError:
                    pass
            # Fallback for very short fragments
            rows = conn.execute("SELECT text FROM chunks").fetchall()
            return any(norm_frag in normalize_fn(r["text"]) for r in rows)

    def search(
        self,
        query: str,
        max_chunks: int = 5,
        max_chars: int = 4800,
        min_vec_auto: float = 0.0,
        tag: str = "",
    ) -> tuple[str, list[str], float]:
        """Hybrid SQLite FTS5 BM25 + vector cosine search returning (formatted_context, citations, best_vec_score)."""
        self.sync(embed_new=True, return_chunks=False)
        q = (query or "").strip()
        if not q:
            return "", [], 0.0

        tag_filter = (tag or "").strip().lower()
        q_tokens = [w for w in re.findall(r"[a-z0-9]+", q.lower()) if len(w) > 2 and w not in KB_STOPWORDS]
        uniq_q = set(q_tokens)
        q_emb = self._embed(q)

        with self._conn() as conn:
            if tag_filter:
                allowed_paths = {
                    r["path"]
                    for r in conn.execute("SELECT path, tags FROM sources").fetchall()
                    if tag_filter in (r["tags"] or "").lower()
                }
                if not allowed_paths:
                    return "", [], 0.0
            else:
                allowed_paths = None

            # 1. SQLite FTS5 BM25 search (weighted: text=1.0, section=2.0, file_name=0.5)
            bm25_scores: dict[int, float] = {}
            fts_q = _fts_query(q)
            if fts_q:
                try:
                    rows = conn.execute(
                        "SELECT chunk_id, source_path, bm25(chunks_fts, 1.0, 2.0, 0.5) AS rank "
                        "FROM chunks_fts WHERE chunks_fts MATCH ? ORDER BY rank LIMIT ?",
                        (fts_q, max(40, max_chunks * 12)),
                    ).fetchall()
                    for r in rows:
                        if allowed_paths is not None and r["source_path"] not in allowed_paths:
                            continue
                        rank = float(r["rank"])
                        # FTS5 bm25() is negative (more negative = stronger match)
                        bm25_scores[int(r["chunk_id"])] = 1.0 / (1.0 + max(0.0, rank + 10.0) / 10.0)
                except sqlite3.OperationalError:
                    pass

            # 2. Vector cosine similarity over normalized float32 matrix
            vec_scores: dict[int, float] = {}
            if q_emb is not None:
                self._ensure_vec_cache(conn)
                if np is not None and self._vec_mat is not None and len(self._vec_ids) > 0:
                    qv = np.asarray(q_emb, dtype=np.float32)
                    if qv.shape[0] == self._vec_mat.shape[1]:
                        qv = qv / (float(np.linalg.norm(qv)) + 1e-9)
                        sims = self._vec_mat @ qv
                        top_k = min(len(self._vec_ids), max(60, max_chunks * 16))
                        if top_k < len(sims):
                            idxs = np.argpartition(sims, -top_k)[-top_k:]
                        else:
                            idxs = range(len(sims))
                        for i in idxs:
                            if allowed_paths is not None and self._vec_paths[i] not in allowed_paths:
                                continue
                            s = float(sims[i])
                            if s > 0.0:
                                vec_scores[self._vec_ids[i]] = s
                        # Also pull exact cosine for any FTS5 hit outside top_k
                        if bm25_scores:
                            id_to_pos = {cid: pos for pos, cid in enumerate(self._vec_ids)}
                            for cid in bm25_scores:
                                pos = id_to_pos.get(cid)
                                if pos is not None and cid not in vec_scores:
                                    vec_scores[cid] = max(0.0, float(sims[pos]))
                elif self._vec_mat:
                    for i, v in enumerate(self._vec_mat):
                        if allowed_paths is not None and self._vec_paths[i] not in allowed_paths:
                            continue
                        if len(v) == len(q_emb):
                            s = self._cos(q_emb, v)
                            if s > 0.0:
                                vec_scores[self._vec_ids[i]] = s

            cand_ids = list(set(bm25_scores.keys()) | set(vec_scores.keys()))
            if not cand_ids:
                return "", [], 0.0

            placeholders = ",".join("?" * len(cand_ids))
            chunk_rows = {
                int(r["id"]): dict(r)
                for r in conn.execute(
                    f"SELECT id, file_name, section, text FROM chunks WHERE id IN ({placeholders})",
                    cand_ids,
                ).fetchall()
            }

        scored: list[tuple[float, float, dict[str, Any]]] = []
        for cid in cand_ids:
            ch = chunk_rows.get(cid)
            if not ch:
                continue
            vec_s = vec_scores.get(cid, 0.0)
            bm_s = bm25_scores.get(cid, 0.0)
            low = ch["text"].lower()
            sec_low = ch["section"].lower()
            uniq_hits = sum(1 for t in uniq_q if t in low)
            head_hits = sum(1 for t in uniq_q if t in sec_low)
            cov = uniq_hits / max(len(uniq_q), 1)
            kw_s = bm_s * 0.42 + cov * 0.28 + min(head_hits, 3) * 0.10
            combined = (vec_s * 0.68 + kw_s) if q_emb is not None else kw_s
            if combined > 0.14:
                scored.append((combined, vec_s, {"file": ch["file_name"], "section": ch["section"], "text": ch["text"]}))

        if not scored:
            return "", [], 0.0
        scored.sort(key=lambda x: x[0], reverse=True)
        best_vec = max(x[1] for x in scored[:3])

        if min_vec_auto > 0.0 and best_vec < min_vec_auto and not KB_TRIGGER_RE.search(q):
            return "", [], best_vec

        picked_blocks: list[str] = []
        citations: list[str] = []
        per_file: dict[str, int] = {}
        total_len = 0
        top_score = scored[0][0]
        for comb_s, _, ch in scored:
            if picked_blocks and comb_s < max(0.34, top_score * 0.72):
                continue
            fname = ch["file"]
            if per_file.get(fname, 0) >= 3:
                continue
            cite = f"{fname} § {ch['section']}"
            block = f"[{cite}]\n{ch['text']}"
            if total_len + len(block) > max_chars and picked_blocks:
                continue
            per_file[fname] = per_file.get(fname, 0) + 1
            picked_blocks.append(block)
            citations.append(cite)
            total_len += len(block)
            if len(picked_blocks) >= max_chunks:
                break

        return "\n\n---\n\n".join(picked_blocks), citations, best_vec

    def list_sources(self, tag: str = "") -> list[dict[str, Any]]:
        tag_filter = (tag or "").strip().lower()
        with self._conn() as conn:
            rows = [
                dict(r)
                for r in conn.execute(
                    "SELECT path, label, chunk_count, indexed_at, pinned, tags FROM sources ORDER BY indexed_at DESC"
                ).fetchall()
            ]
        if tag_filter:
            rows = [r for r in rows if tag_filter in (r.get("tags") or "").lower()]
        return rows

    def remove_source(self, target: str) -> tuple[bool, str]:
        t = (target or "").strip()
        if not t:
            return False, "Provide a source path or label to remove."
        with self._lock, self._conn() as conn:
            row = conn.execute(
                "SELECT path, label FROM sources WHERE path = ? OR label = ? LIMIT 1", (t, t)
            ).fetchone()
            if not row:
                return False, f"No indexed source matching '{t}'."
            p = row["path"]
            conn.execute("DELETE FROM chunks WHERE source_path = ?", (p,))
            conn.execute("DELETE FROM chunks_fts WHERE source_path = ?", (p,))
            conn.execute("DELETE FROM sources WHERE path = ?", (p,))
            conn.commit()
            self._db_rev += 1
        return True, f"Removed '{row['label']}' ({p}) from Anthos KB."

    def stats(self) -> dict[str, Any]:
        with self._conn() as conn:
            src_n = conn.execute("SELECT COUNT(*) FROM sources").fetchone()[0]
            pin_n = conn.execute("SELECT COUNT(*) FROM sources WHERE pinned = 1").fetchone()[0]
            ch_n = conn.execute("SELECT COUNT(*) FROM chunks").fetchone()[0]
            emb_n = conn.execute("SELECT COUNT(*) FROM chunks WHERE emb IS NOT NULL").fetchone()[0]
        size_kb = round(self.db_path.stat().st_size / 1024, 1) if self.db_path.exists() else 0.0
        return {
            "db_path": str(self.db_path),
            "sources": src_n,
            "pinned_sources": pin_n,
            "chunks": ch_n,
            "embedded_chunks": emb_n,
            "size_kb": size_kb,
        }


if __name__ == "__main__":
    import sys

    repo_root = Path(__file__).resolve().parents[2]
    kb = KnowledgeBase([repo_root / "knowledge", Path.home() / "ai-knowledge" / "world"])
    q = " ".join(sys.argv[1:]) or "PLH-F 5 calibrated accountability KPIs neonatal mortality"
    ctx, cites, top_vec = kb.search(q)
    print("KB stats:", kb.stats())
    print(f"Top vector score: {top_vec:.3f}")
    print("Citations:", cites)
    print("\n" + ctx[:1200])

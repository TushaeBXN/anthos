#!/usr/bin/env python3
"""Scan SWE-chat parquet for REG-01 / REG-03 code patterns. Review output manually."""
import argparse
import hashlib
import json
import re
from pathlib import Path
import pandas as pd

PATTERNS = [
    ("REG-01-range-len-minus-1", re.compile(r"range\s*\(\s*len\s*\([^)]*\)\s*-\s*1\s*\)")),
    ("REG-01-index-plus-1",      re.compile(r"\w+\s*\[\s*i\s*\+\s*1\s*\]")),
    ("REG-03-lambda-invoke",     re.compile(r"\(\s*lambda\s+[^:]+:[^)]*\)\s*\(")),
    ("REG-03-lambda-assign",     re.compile(r"\w+\s*=\s*lambda\s+[^:]+:")),
]
TS_COLS = ("created_at", "timestamp", "date", "created", "time")


def text_of(row) -> str:
    # SWE-chat stores code in both `content` and `tool_input_json` / `command`
    if isinstance(row, dict) and ("tool_input_json" in row or "command" in row):
        parts = [str(row.get(k)) for k in ("file_path", "content", "tool_input_json", "command") if row.get(k)]
        if parts:
            return "\n".join(parts)
    for c in ("conversation", "messages", "content", "text", "body"):
        if c in row and isinstance(row[c], str):
            return row[c]
    for c in ("conversation", "messages"):
        if c in row and hasattr(row[c], "__iter__") and not isinstance(row[c], (str, bytes, dict)):
            return "\n".join(
                str(t.get("content", t)) if isinstance(t, dict) else str(t)
                for t in row[c]
            )
    return "\n".join(str(v) for v in row.values() if isinstance(v, str))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", default="", help="Local .parquet path")
    ap.add_argument("--stream-hf", default="", help="Stream directly from HF repo (e.g. SALT-NLP/SWE-chat) using 0 disk")
    ap.add_argument("--data-file", default="conversations.parquet", help="File inside HF repo when using --stream-hf")
    ap.add_argument("--max-scan-rows", type=int, default=20000, help="Stop streaming after scanning this many rows")
    ap.add_argument("--out", default="candidates.jsonl")
    ap.add_argument("--max-per-pattern", type=int, default=25)
    ap.add_argument("--min-chars", type=int, default=40)
    ap.add_argument("--dedupe", action="store_true")
    ap.add_argument("--since", default=None, help="YYYY-MM-DD")
    ap.add_argument(
        "--require-both-reg01",
        action="store_true",
        help="Only keep REG-01-index-plus-1 if REG-01-range-len-minus-1 also matched the same row",
    )
    args = ap.parse_args()

    since = pd.to_datetime(args.since).to_pydatetime().replace(tzinfo=None) if args.since else None
    ts_col: str | None = None

    if args.stream_hf:
        from datasets import load_dataset

        ds = load_dataset(args.stream_hf, data_files=args.data_file, split="train", streaming=True)
        row_iter = enumerate(ds)
    else:
        if not args.input:
            raise SystemExit("Provide either --input <local.parquet> or --stream-hf <repo_id>")
        df = pd.read_parquet(args.input)
        ts_col = next((c for c in TS_COLS if c in df.columns), None)
        if since and not ts_col:
            print("WARN: --since set but no timestamp column found; skipping date filter.")
        row_iter = ((int(idx), row.to_dict()) for idx, row in df.iterrows())

    counts = {pid: 0 for pid, _ in PATTERNS}
    seen, written, scanned, skipped_old, skipped_dup = set(), 0, 0, 0, 0
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    with open(args.out, "w", encoding="utf-8") as f:
        for idx, row in row_iter:
            scanned += 1
            if args.stream_hf and scanned > args.max_scan_rows:
                break
            if all(v >= args.max_per_pattern for v in counts.values()):
                break
            if ts_col is None and isinstance(row, dict):
                ts_col = next((c for c in TS_COLS if c in row), None) or ""
            if since and ts_col:
                try:
                    ts = pd.to_datetime(row[ts_col]).to_pydatetime().replace(tzinfo=None)
                except Exception:
                    ts = None
                if ts is None or ts < since:
                    skipped_old += 1
                    continue
            text = text_of(row)
            if len(text) < args.min_chars:
                continue
            hits = [(pid, m.group(0)) for pid, rx in PATTERNS if (m := rx.search(text))]
            if args.require_both_reg01:
                hit_ids = {p for p, _ in hits}
                if "REG-01-index-plus-1" in hit_ids and "REG-01-range-len-minus-1" not in hit_ids:
                    hits = [h for h in hits if h[0] != "REG-01-index-plus-1"]
            hits = [h for h in hits if counts[h[0]] < args.max_per_pattern]
            if not hits:
                continue
            if args.dedupe:
                h = hashlib.sha256(re.sub(r"\s+", " ", text[:400]).lower().encode()).hexdigest()
                if h in seen:
                    skipped_dup += 1
                    continue
                seen.add(h)
            for pid, _ in hits:
                counts[pid] += 1
            rec = {
                "row_index": int(idx),
                "patterns": [{"id": p, "match": m} for p, m in hits],
                "text_snippet": text[:2000],
                "full_text_len": len(text),
            }
            if ts_col:
                rec["timestamp"] = str(row.get(ts_col, ""))
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            written += 1

    print(f"Scanned {scanned} rows -> Wrote {written} -> {args.out}", flush=True)
    if args.dedupe:
        print(f"  skipped {skipped_dup} dupes", flush=True)
    if since:
        print(f"  skipped {skipped_old} too old", flush=True)
    for pid, n in counts.items():
        print(f"  {pid}: {n}", flush=True)
    if args.stream_hf:
        import os
        os._exit(0)


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
ingest_security_books.py — Stream curated defensive Security / Cloud / Linux / Networking PDFs
from Brian's private `TushaeBXN/Security-Books` repo directly into Anthos's SQLite FTS5 + Vector KB
(`~/.anthos_kb.db`), deleting each temporary PDF immediately after indexing so SSD usage stays minimal.
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.parse
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from anthos_knowledge import KnowledgeBase, _extract_text

REPO = "TushaeBXN/Security-Books"

# Curated 26 defensive / architectural / operational books & guides across 5 pillars
# (zero offensive exploit kits, zero exam dumps, zero scanned handwriting PDFs)
CURATED_BOOKS: list[tuple[str, str]] = [
    # Pillar 1: Zero Trust, Blue Team, SOC, Incident Response & Forensics
    ("zero Trust Archi.pdf", "security-book,zero-trust,architecture"),
    ("Blue Team cheat Sheet.pdf", "security-book,blue-team,defense"),
    ("100 Security Operation Center Tools.pdf", "security-book,soc,defense"),
    ("RANSOMWARE DEFENSE REPORT.pdf", "security-book,ransomware,defense"),
    ("Common Sense Guide to Mitigating Insider Threats, v7.pdf", "security-book,insider-threat,defense"),
    ("CHFI_v01_Computer_Forensics_Investigation_Procedures_&_Response.pdf", "security-book,forensics,ir"),
    ("windows event log analysis.pdf", "security-book,windows,logs,ir"),
    # Pillar 2: Standards, Frameworks, AI Security & AppSec Governance
    ("NIST Cyber Security Framework - Overview.pdf", "security-book,nist,governance"),
    ("OWASP Top 10 for  LLM Applications 2025.pdf", "security-book,owasp,ai-security"),
    ("OWASP Top 10 Vulnerabilities -1.pdf", "security-book,owasp,appsec"),
    ("MITRE ATTACKS.pdf", "security-book,mitre,threat-intel"),
    ("Building an Application Security Program.pdf", "security-book,appsec,governance"),
    ("Utilizing Generative AI for Cyber Defense Strategies.pdf", "security-book,ai-security,defense"),
    # Pillar 3: Network Defense, Perimeter Security, TLS/OpenSSL & SD-WAN
    ("Network Defense_ Fundamentals & Protocols.pdf", "security-book,networking,defense"),
    ("Network Defense_ Perimeter Defense Mechanisms.pdf", "security-book,networking,firewall"),
    ("O_Reilly - Network Security with OpenSSL Ebook - Fly.pdf", "security-book,cryptography,tls"),
    ("CISCO SD-WAN _ NAT - Part 1.pdf", "security-book,networking,cloud"),
    ("FirewallChecklist.pdf", "security-book,networking,firewall"),
    ("Subnetting.pdf", "security-book,networking"),
    # Pillar 4: Linux, Bash & Cross-Platform DevOps Automation
    ("Linux Networking Cookbook.pdf", "security-book,linux,networking"),
    ("Linux_Shell_Scripting_Cookbook,_Second_Edition.pdf", "security-book,linux,bash"),
    ("BashNotesForProfessionals.pdf", "security-book,linux,bash"),
    ("Scripting_Automation_with_Bash,_PowerShell,_and_Python@book_network.pdf", "security-book,devops,automation"),
    # Pillar 5: API Security, Phishing Defense, Strategy & Terminology
    ("API Security threats.pdf", "security-book,api,appsec"),
    ("Learn how to prevent phishing attacks.pdf", "security-book,phishing,defense"),
    ("Cybersecurity_Strategies_and_Best_Practices_A_Comprehensive_Guide.pdf", "security-book,strategy,defense"),
    ("Cissp_Glossary.pdf", "security-book,glossary,governance"),
]


def _download_raw_via_gh(repo_path: str, dest: Path) -> None:
    enc = urllib.parse.quote(repo_path, safe="/")
    endpoint = f"repos/{REPO}/contents/{enc}"
    with open(dest, "wb") as out_f:
        proc = subprocess.run(
            ["gh", "api", "-H", "Accept: application/vnd.github.raw", endpoint],
            stdout=out_f,
            stderr=subprocess.PIPE,
            timeout=120,
        )
    if proc.returncode != 0 or dest.stat().st_size < 1024:
        err = proc.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"gh api failed ({proc.returncode}, size={dest.stat().st_size}): {err[:200]}")


def main() -> None:
    ap = argparse.ArgumentParser(description="Stream curated Security-Books PDFs into Anthos SQLite KB")
    ap.add_argument("--limit", type=int, default=0, help="Only process first N books (0 = all)")
    ap.add_argument("--max-chunks-per-book", type=int, default=260, help="Cap chunks per book (evenly sampled)")
    ap.add_argument("--dry-run", action="store_true", help="Print curated list without downloading")
    args = ap.parse_args()

    items = CURATED_BOOKS[: args.limit] if args.limit > 0 else CURATED_BOOKS
    if args.dry_run:
        for idx, (path, tags) in enumerate(items, 1):
            print(f"{idx:2d}. {path}  [{tags}]")
        return

    repo_root = Path(__file__).resolve().parents[2]
    kb = KnowledgeBase([repo_root / "knowledge", Path.home() / "ai-knowledge" / "world"])
    existing = {s["path"] for s in kb.list_sources()}

    tmp_dir = Path(tempfile.mkdtemp(prefix="anthos_book_stream_"))
    t_start = time.time()
    indexed = unchanged = skipped = failed = total_chunks = 0

    try:
        for idx, (repo_path, tags) in enumerate(items, 1):
            source_key = f"book://security-books/{repo_path}"
            if source_key in existing:
                print(f"[{idx:2d}/{len(items)}] SKIP (already indexed): {repo_path}", flush=True)
                unchanged += 1
                continue

            tmp_pdf = tmp_dir / Path(repo_path).name
            t0 = time.time()
            try:
                _download_raw_via_gh(repo_path, tmp_pdf)
                mb = tmp_pdf.stat().st_size / (1024 * 1024)
                text = _extract_text(tmp_pdf)
                # Delete raw PDF immediately once text is extracted
                tmp_pdf.unlink(missing_ok=True)

                if len(text.strip()) < 300:
                    print(f"[{idx:2d}/{len(items)}] SKIP (scanned/no text layer, {mb:.1f} MB): {repo_path}", flush=True)
                    skipped += 1
                    continue

                res = kb.ingest_document(
                    source_key=source_key,
                    file_name=Path(repo_path).name,
                    text=text,
                    tags=tags,
                    pinned=True,
                    embed=True,
                    max_chunks=args.max_chunks_per_book,
                )
                dt = time.time() - t0
                if res["status"] == "indexed":
                    indexed += 1
                    total_chunks += res["chunks"]
                    print(
                        f"[{idx:2d}/{len(items)}] OK ({mb:.1f} MB -> {res['chunks']} chunks, "
                        f"{res.get('embedded', 0)} embedded in {dt:.1f}s): {repo_path}",
                        flush=True,
                    )
                elif res["status"] == "unchanged":
                    unchanged += 1
                    print(f"[{idx:2d}/{len(items)}] UNCHANGED: {repo_path}", flush=True)
                else:
                    skipped += 1
                    print(f"[{idx:2d}/{len(items)}] EMPTY ({res['status']}): {repo_path}", flush=True)
            except Exception as e:
                failed += 1
                print(f"[{idx:2d}/{len(items)}] FAIL ({e}): {repo_path}", flush=True)
            finally:
                tmp_pdf.unlink(missing_ok=True)
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)

    with kb._conn() as conn:
        conn.execute("PRAGMA wal_checkpoint(TRUNCATE)")
    st = kb.stats()
    elapsed = time.time() - t_start
    print(
        f"\nDONE in {elapsed:.1f}s | indexed={indexed} unchanged={unchanged} skipped={skipped} failed={failed} "
        f"| new_chunks={total_chunks} | DB={st['size_kb']/1024:.1f} MB "
        f"({st['sources']} sources, {st['pinned_sources']} pinned books, {st['chunks']} chunks, {st['embedded_chunks']} embedded)",
        flush=True,
    )


if __name__ == "__main__":
    main()

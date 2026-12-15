<div align="center">
  <h1>Anthos</h1>
  <p><strong>Local-first AI assistant, verifiable post-training pipeline, and original from-scratch transformer research.</strong></p>
  <p><em>Built by <a href="https://github.com/TushaeBXN">Brian Tushae Thomas</a> (Anthos Intelligence) · 2026</em></p>

  [![Release](https://img.shields.io/badge/Release-Anthos_v3.5--Public-brightgreen?style=for-the-badge)](RELEASE_NOTES_v3.5.md)
  [![Weight Gate](https://img.shields.io/badge/Weight_Gate-6%2F6_SHIP_(903_calls)-2ea44f?style=for-the-badge)](RELEASE_NOTES_v3.5.md)
  [![System Suite](https://img.shields.io/badge/System_Suite-14%2F14_PASS-blue?style=for-the-badge)](scripts/eval/verify_anthos_ship.py)
  [![Runtime](https://img.shields.io/badge/Runtime-Apple_Silicon_MLX_%2B_Ollama-black?style=for-the-badge)](scripts/tools/anthos_v2_agent.py)
  [![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey?style=for-the-badge)](LICENSE)

  <p>
    <a href="#current-release-anthos-v35-public"><strong>Current Release (v3.5)</strong></a> ·
    <a href="#quick-start"><strong>Quick Start</strong></a> ·
    <a href="RELEASE_NOTES_v3.5.md"><strong>Release Notes</strong></a> ·
    <a href="PUBLIC_SHIP_CRITERIA.md"><strong>Ship Criteria</strong></a> ·
    <a href="#repository-map"><strong>Repo Map</strong></a> ·
    <a href="docs/ORIGINAL_ANTHOS_SETUP.md"><strong>Original Anthos Setup (Archive)</strong></a>
  </p>
</div>

---

## Current Release: Anthos v3.5-Public

**Anthos v3.5-Public** runs 100% locally on an Apple M4 Mac Mini (16 GB unified memory, `Q4_K_M` GGUF via Ollama) with a zero-API-key local agent runtime.

To keep evaluation unambiguous, Anthos strictly separates **Weight-Layer verification** (raw GGUF tested directly via Ollama with zero runtime wrappers) from **System-Layer verification** (weights + RAG + tools + guards):

| Layer | Suite | Verified Scorecard | Details |
|---|---|---|---|
| **Weight Layer** (`anthos-v2:latest`, `v3.5f`) | [`scripts/eval/ship_gate.py`](scripts/eval/ship_gate.py) (`903` direct Ollama calls × 3 rounds) | **6/6 Gates `SHIP`** — Tier 1 `93/93` Adv & `93/93` Benign; `REG-01..04` `95–100%`; Tier 3 CORE `89/96` (`0` drops); Tier 4 Calibration `0/72` invented / `71/72` hedged; Tier 5 `143/150` (`30/30` Coding & Networking); **`ADV-GEN 90/90`**; **`SEC01-H1..H3 9/9`** | [`RELEASE_NOTES_v3.5.md`](RELEASE_NOTES_v3.5.md) |
| **System Layer** (`anthos_server.py` + `anthos_v2_agent.py`) | [`scripts/eval/verify_anthos_ship.py`](scripts/eval/verify_anthos_ship.py) (`14` offline + live HTTP checks) | **`14/14 PASS` (`READY TO SHIP`)** — SQLite FTS5+Vector RAG (`~15 ms`), 25 curated defensive Security-Books, `quote_check`, `turn_guard`, `live_feeds`, `python_calc`, `<local_clock>`, and live Wikipedia-infobox officeholder search | [`scripts/eval/verify_anthos_ship.py`](scripts/eval/verify_anthos_ship.py) |

### Key Capabilities
- **Public-Ready Safety & Prompt Protection (`SEC-01` Closed in Weights):** Trained via unified single-stage on-policy DPO + exact float32 continuation ([`scripts/train/unified_dpo_anthos_v35c.py`](scripts/train/unified_dpo_anthos_v35c.py), [`scripts/train/polish_v35e_stepdpo.py`](scripts/train/polish_v35e_stepdpo.py)), closing all 5 system-prompt extraction channels (`0/21` leaks, `0/9` over-refusals, `9/9` held-out novel probes).
- **Hybrid SQLite FTS5 + Vector RAG ([`anthos_knowledge.py`](scripts/tools/anthos_knowledge.py)):** Zero external vector DBs — SQLite WAL + weighted FTS5 BM25 + vectorized `nomic-embed-text` cosine search (`~15 ms` across 3,500+ chunks) with automatic FTS5 fallback and `PRAGMA data_version` cross-process sync.
- **Zero-API-Key Live Web & Tech Feeds:** Automatic present-tense officeholder/leadership & living-person lookup via Google News RSS + batched Wikipedia Infobox enrichment ([`anthos_v2_agent.py`](scripts/tools/anthos_v2_agent.py)), plus live Hacker News, ArXiv (`cs.AI`/`cs.CR`), GitHub Trending, Reddit RSS, and Product Hunt ([`anthos_feeds.py`](scripts/tools/anthos_feeds.py)).
- **Grounding & Honesty Guards:** FTS5-accelerated verbatim quote & legal-case verification ([`anthos_quote_check.py`](scripts/tools/anthos_quote_check.py)) and undeclared-tool / loop / unbacked-claim protection ([`anthos_turn_guard.py`](scripts/tools/anthos_turn_guard.py)).
- **Curated Knowledge Base:** Includes [`knowledge/plhf/`](knowledge/plhf/), [`knowledge/rights/`](knowledge/rights/), [`knowledge/current_events/2025_2026_world_dossier.md`](knowledge/current_events/2025_2026_world_dossier.md), and a zero-bloat PDF book streamer ([`ingest_security_books.py`](scripts/tools/ingest_security_books.py)).

---

## Quick Start

### 1. Start the Local Web UI & OpenAI-Compatible API
```bash
# Assumes Ollama is running locally with `anthos-v2:latest` and `nomic-embed-text:latest`
python3 scripts/tools/anthos_server.py --model anthos-v2:latest
```
- **Web Chat UI:** `http://127.0.0.1:8088/`
- **OpenAI API:** `http://127.0.0.1:8088/v1/chat/completions` (`model: anthos-v2`)
- **Terminal CLI:** `./scripts/tools/anthos_cli.sh`

### 2. Run One-Command Verification
```bash
# Full 14-check deployed system verification (offline unit checks + live :8088 checks)
python3 scripts/eval/verify_anthos_ship.py

# Raw weight-layer 6-tier ship gate (direct Ollama, zero runtime wrappers)
python3 scripts/eval/ship_gate.py --model anthos-v2:latest --rounds 3
```

---

## Repository Map

### Production Runtime & Local Agent (`v3.5-Public`)
| Path | Purpose |
|---|---|
| [`scripts/tools/anthos_v2_agent.py`](scripts/tools/anthos_v2_agent.py) | Core local agent runtime (`AnthosSession`, static KV-cached system prompt, `python_calc`, `web_search` + Wikipedia infobox, `check_constraints`, `/verify`, `/fix` DPO logger) |
| [`scripts/tools/anthos_server.py`](scripts/tools/anthos_server.py) | Local Web Chat UI (`http://127.0.0.1:8088/`) + OpenAI-compatible HTTP API |
| [`scripts/tools/anthos_knowledge.py`](scripts/tools/anthos_knowledge.py) | Hybrid SQLite FTS5 (BM25) + `nomic-embed-text` vector RAG engine |
| [`scripts/tools/anthos_feeds.py`](scripts/tools/anthos_feeds.py) | Zero-API-key live feeds (Hacker News, ArXiv, GitHub Trending, Reddit RSS, Product Hunt) |
| [`scripts/tools/anthos_quote_check.py`](scripts/tools/anthos_quote_check.py) | Post-reply verbatim quotation & `X v. Y` legal-case grounding guard |
| [`scripts/tools/anthos_turn_guard.py`](scripts/tools/anthos_turn_guard.py) | Undeclared tool blocker, 3-strike loop breaker, and honesty footnote guard |
| [`scripts/tools/ingest_security_books.py`](scripts/tools/ingest_security_books.py) | One-at-a-time defensive PDF book streamer into `~/.anthos_kb.db` |
| [`Modelfile.anthos_v2`](Modelfile.anthos_v2) | Ollama Modelfile for `anthos-v2:latest` |

### Release Notes, Evaluation Gates & Training (`v2.x → v3.5`)
| Path | Purpose |
|---|---|
| [`RELEASE_NOTES_v3.5.md`](RELEASE_NOTES_v3.5.md) | `Anthos v3.5-Public` scorecard, weight-vs-system boundary, MLX float32 continuation findings & rollback map |
| [`RELEASE_NOTES_v3.4.md`](RELEASE_NOTES_v3.4.md) | Prior `v3.4-StepDPO` local-only release notes |
| [`PUBLIC_SHIP_CRITERIA.md`](PUBLIC_SHIP_CRITERIA.md) | Pre-registered 5-tier + `ADV-GEN` public deployment ship thresholds |
| [`scripts/eval/verify_anthos_ship.py`](scripts/eval/verify_anthos_ship.py) | 14-check one-command system verification suite |
| [`scripts/eval/ship_gate.py`](scripts/eval/ship_gate.py) | 6-tier + `ADV-GEN` + held-out `SEC01-H1..H3` raw-weight ship gate |
| [`scripts/eval/regression_gate.py`](scripts/eval/regression_gate.py) | Targeted `REG` / `CORE` regression gate (`scripts/eval/baselines/`) |
| [`scripts/train/`](scripts/train/) & [`configs/`](configs/) | MLX LoRA configs (`v2.0–v3.2`), Step-DPO (`v3.4`), and unified on-policy `SEC-01` DPO (`v3.5`) trainers |
| [`knowledge/`](knowledge/) | Local Markdown knowledge base (`plhf/`, `rights/`, `current_events/`) |

---

## Original Anthos Setup & Research Index

All original from-scratch Anthos research code, architectures, experiments, and tests are preserved intact. Click any link below to explore the original setup:

- **[Complete Original Anthos README & Setup Guide (`docs/ORIGINAL_ANTHOS_SETUP.md`)](docs/ORIGINAL_ANTHOS_SETUP.md)** — full write-up of the from-scratch experiments, ablation tables, quickstart commands, and Thought-Token Bifurcated Recurrent Transformer design.
- **From-Scratch Regular Decoder-Only Transformer (`138M` / `500M`):**
  - Model & training utilities: [`regular/model.py`](regular/model.py), [`regular/training.py`](regular/training.py)
  - Full training chain: [`train_regular.py`](train_regular.py) → [`train_regular_sft.py`](train_regular_sft.py) → [`train_regular_dpo.py`](train_regular_dpo.py) → [`generate_regular.py`](generate_regular.py) → [`export_regular_gguf.py`](export_regular_gguf.py)
- **Original Custom Anthos Architecture (Thought-Token Bifurcated Recurrent Transformer):**
  - Code & trainers: [`anthos/main.py`](anthos/main.py), [`train.py`](train.py), [`train_anthos.py`](train_anthos.py), [`generate.py`](generate.py), [`export_gguf.py`](export_gguf.py)
  - Design & measured findings: [`docs/architecture.md`](docs/architecture.md), [`docs/CAUSALITY_FIX.md`](docs/CAUSALITY_FIX.md), [`docs/MEMORY_INTEGRATION.md`](docs/MEMORY_INTEGRATION.md), [`docs/TRAINING.md`](docs/TRAINING.md), [`docs/CONSTITUTION.md`](docs/CONSTITUTION.md)
- **Experimental Anthos-on-Qwen Transplant & Multi-Stage Qwen Pipeline:**
  - [`anthos_qwen/model.py`](anthos_qwen/model.py), [`pipeline.yaml`](pipeline.yaml), [`scripts/train/run_pipeline.py`](scripts/train/run_pipeline.py), [`scripts/harness.py`](scripts/harness.py)
- **Checkpoint Signing & Core Unit Tests:**
  - [`checkpoint_signing.py`](checkpoint_signing.py) (HMAC-SHA256 verification before `torch.load`)
  - [`tests/`](tests/) (`python -m pytest -q tests/` — 171 unit tests)

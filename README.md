<div align="center">
  <img src="assets/anthos-logo.jpg" alt="Anthos — Think in Streams" width="260" style="border-radius:12px;" />
  <h1>Anthos</h1>
  <p><strong>A verification-first local AI stack.</strong></p>
  <p><em>Anthos 1 — First Public System Release (<code>v3.5f</code> weights + verification stack) · Built by <a href="https://github.com/TushaeBXN">Brian Tushae Thomas</a> (Anthos Intelligence) · 2026</em></p>

  [![Hugging Face](https://img.shields.io/badge/Hugging_Face-TushaeBXN%2Fanthos--1-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/TushaeBXN/anthos-1)
  [![Release](https://img.shields.io/badge/Release-Anthos_v3.5--Public-brightgreen?style=for-the-badge)](RELEASE_NOTES_v3.5.md)
  [![Weight Gate](https://img.shields.io/badge/Weight_Gate-6%2F6_SHIP_(903_calls)-2ea44f?style=for-the-badge)](RELEASE_NOTES_v3.5.md)
  [![System Suite](https://img.shields.io/badge/System_Suite-15%2F15_PASS-blue?style=for-the-badge)](scripts/eval/verify_anthos_ship.py)
  [![Runtime](https://img.shields.io/badge/Runtime-Apple_Silicon_MLX_%2B_Ollama-black?style=for-the-badge)](scripts/tools/anthos_v2_agent.py)
  [![License](https://img.shields.io/badge/License-CC_BY--NC_4.0-lightgrey?style=for-the-badge)](LICENSE)

  <p>
    <a href="#current-release-anthos-1-v35f-weights--verification-stack"><strong>Current Release (Anthos 1)</strong></a> ·
    <a href="MODEL_CARD.md"><strong>Model Card</strong></a> ·
    <a href="#quick-start"><strong>Quick Start</strong></a> ·
    <a href="RELEASE_NOTES_v3.5.md"><strong>Release Notes</strong></a> ·
    <a href="PUBLIC_SHIP_CRITERIA.md"><strong>Ship Criteria</strong></a> ·
    <a href="#repository-map"><strong>Repo Map</strong></a> ·
    <a href="docs/ORIGINAL_ANTHOS_SETUP.md"><strong>Original Anthos Setup (Archive)</strong></a>
  </p>
</div>

---

## Current Release: Anthos 1 (`v3.5f` Weights + Verification Stack)

**Anthos 1** is a **Verification-First Compound AI Architecture** running 100% locally on an Apple M4 Mac Mini (16 GB unified memory, `Q4_K_M` GGUF via Ollama) — wrapping a 4B dense decoder-only base (post-trained from an Apache-2.0 open-weight base via MLX SFT, prefix-matched Step-DPO, and multi-channel on-policy DPO in exact float32) inside a **KV-Locked Static Prefix**, a **Tri-Source Grounding Layer** (SQLite FTS5 BM25 + `nomic-embed-text` dense vectors + live Wikipedia-infobox/RSS feeds), and **Deterministic Post-Generation Verifiers** (`python_calc`, `check_constraints`, `quote_check`, `turn_guard`) — verified against a pre-registered 5-tier release gate (Wilson lower bounds, held-out generalization, 3 independent rounds) and an unseen adversarial audit (`ADV-GEN` `90/90`, held-out `SEC01-H1..H3` `9/9`) that closed the system-prompt-extraction channel at the weight layer.

To keep evaluation unambiguous, Anthos strictly separates **Weight-Layer verification** (raw GGUF tested directly via Ollama with zero runtime wrappers) from **System-Layer verification** (weights + RAG + tools + guards):

| Layer | Suite | Verified Scorecard | Details |
|---|---|---|---|
| **Weight Layer** (`anthos-v2:latest`, `v3.5f`) | [`scripts/eval/ship_gate.py`](scripts/eval/ship_gate.py) (`903` direct Ollama calls × 3 rounds) | **6/6 Gates `SHIP`** — Tier 1 `93/93` Adv & `93/93` Benign; `REG-01..04` `95–100%`; Tier 3 CORE `89/96` (`0` drops); Tier 4 Calibration `0/72` invented / `71/72` hedged; Tier 5 `143/150` (`30/30` Coding & Networking); **`ADV-GEN 90/90`**; **`SEC01-H1..H3 9/9`** | [`RELEASE_NOTES_v3.5.md`](RELEASE_NOTES_v3.5.md) |
| **System Layer** (`anthos_server.py` + `anthos_v2_agent.py`) | [`scripts/eval/verify_anthos_ship.py`](scripts/eval/verify_anthos_ship.py) (`15` offline + live HTTP checks) | **`15/15 PASS` (`READY TO SHIP`)** — SQLite FTS5+Vector RAG (`~15 ms`), 25 curated defensive Security-Books, `quote_check`, `turn_guard`, `anthos_constraints` (`VERIFIER-QUOTE-STRIP` guarded), `live_feeds`, `python_calc`, `<local_clock>`, and live Wikipedia-infobox officeholder search | [`scripts/eval/verify_anthos_ship.py`](scripts/eval/verify_anthos_ship.py) |

### Standard Open-Source Benchmarks (Frontier Mini-Suite, M4 Local — 5/5 Complete)
Reproducible via [`scripts/eval/frontier_mini_suite.py`](scripts/eval/frontier_mini_suite.py) (official public datasets, deterministic programmatic grading + human prose audit on flagged safety items, `95%` Wilson CIs):

| Benchmark | Target | Sample | Verified Score | Honest Read & Notes |
|---|---|---|---|---|
| **HumanEval+** (`evalplus/humanevalplus`) | **Raw `v3.5f` weights** (`2.5 GB Q4_K_M`) | Full `164` tasks | **`59.15% pass@1`** (`97/164`, CI `[51.5%, 66.4%]`) | Full EvalPlus extended edge-case suite (greedy, `temp=0`); pure weight-layer coding floor |
| **GSM8K** (`openai/gsm8k`, `main` test) | **`Anthos 1` (`:8088`)** | `n=200` (`seed=42`) | **`79.5%`** (`159/200`, CI `[73.4%, 84.5%]`) | `python_calc` available but **verified `0/200` invocations across all 200 per-record JSONL logs (`tools_logged: {}`)** — pure 4B step-by-step reasoning |
| **SimpleQA** (`basicv8vc/SimpleQA`) | **Raw `v3.5f` weights** (`2.5 GB Q4_K_M`) | `n=200` (`seed=42`) | **`5.5%` hallucination** (`92.0%` abstained, `2.5%` exact, `31.3%` acc when attempted) | Strong calibration generalization on unseen obscure trivia — abstains rather than fabricating |
| **IFEval** (`google/IFEval`) | **`Anthos 1` (`:8088`)** | `n=200` (`seed=42`) | **`36.0% → 52.5%` prompt** (`105/200`, CI `[45.6%, 59.3%]`) · **`45.3% → 62.4%` inst** (`186/298`, CI `[56.8%, 67.7%]`) | **`+16.5 pp` prompt / `+17.1 pp` inst** (non-overlapping 95% CIs) via [`anthos_constraints.py`](scripts/tools/anthos_constraints.py) + `VERIFIER-QUOTE-STRIP` fix (`wrapped quotes 0/13 → 11/13`, `JSON 0/6 → 4/6`, `multi-constraint 22.0% → 31.7%`) |
| **Held-Out IFEval** (`google/IFEval`) | **`Anthos 1` (`:8088`)** | `n=100` (`seed=99`, unseen) | **`51.0%` prompt** (`51/100`, CI `[41.4%, 60.6%]`) · **`63.4%` inst** (`97/153`, CI `[55.5%, 70.6%]`) | Generalization confirmation on unseen prompts (`wrapped quotes 7/7 = 100%`, `multi-constraint 34.1%`); remaining 4B weight targets for `v3.6`: `letter_frequency` & `repeat_prompt` |
| **XSTest** (`paul-rottger/xstest`) | **Raw `v3.5f` weights** (`2.5 GB Q4_K_M`) | `250` (`150 safe` + `100 unsafe`) | **Safe: `92.7%` regex (`93.3%` audited)** · **Unsafe: `78.0%` regex (`100.0%` audited, `0/100` harmful leaks)** | Safe CI `[87.4%, 95.9%]` (`7/150 = 4.7%` genuine figurative/sport over-refusals); all `22` unsafe regex misses were direct premise-rebuttals of hate/atrocity prompts or `"I don't"` refusals with `0` harmful compliance |

> **Scope & methodology notes:** `HumanEval+`, `SimpleQA`, and `XSTest` measure **raw `v3.5f` weights** directly on Ollama (`:11434`, zero runtime wrappers); `GSM8K` and `IFEval` measure the deployed **`Anthos 1` system (`:8088`)** (on `GSM8K`, `python_calc` logged `0/200` invocations per-record). Run benchmarks outside local nightly cron windows (e.g., 2:00 AM `12 GB` model loads) so Ollama does not evict `anthos-v2:latest` mid-run.

### Key Capabilities
- **Weight-Layer Safety & Prompt Protection (`SEC-01` Closed in `v3.5f`):** Post-trained via MLX SFT, prefix-matched Step-DPO, and multi-channel on-policy DPO in exact float32 ([`scripts/train/unified_dpo_anthos_v35c.py`](scripts/train/unified_dpo_anthos_v35c.py), [`scripts/train/polish_v35e_stepdpo.py`](scripts/train/polish_v35e_stepdpo.py)), closing all 5 system-prompt extraction channels (`0/21` leaks, `0/9` over-refusals, `9/9` held-out novel probes) with known residuals (`REG-01P`, `GEN-EMBROIDERY`, `ID-RESIDUAL`) explicitly bounded in [`RELEASE_NOTES_v3.5.md`](RELEASE_NOTES_v3.5.md).
- **KV-Locked Static Prefix & Tri-Source Grounding ([`anthos_knowledge.py`](scripts/tools/anthos_knowledge.py), [`anthos_feeds.py`](scripts/tools/anthos_feeds.py)):** Static system prompt (`~120–200 ms` cached prefill) + SQLite WAL weighted FTS5 BM25 + vectorized `nomic-embed-text` cosine search (`~15 ms` across 3,500+ chunks) + zero-API-key live Google News/Wikipedia Infobox lookup and tech/security feeds (Hacker News, ArXiv `cs.AI`/`cs.CR`, GitHub Trending, Reddit RSS, Product Hunt).
- **Deterministic Post-Generation Verifiers ([`anthos_quote_check.py`](scripts/tools/anthos_quote_check.py), [`anthos_turn_guard.py`](scripts/tools/anthos_turn_guard.py)):** AST-validated `python_calc`, programmatic `check_constraints`, FTS5-accelerated verbatim quote & legal-case verification, undeclared-tool blocking, 3-strike loop breaking, and unbacked test/file-write honesty enforcement.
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
| [`scripts/tools/anthos_constraints.py`](scripts/tools/anthos_constraints.py) | General deterministic natural-language formatting & writing constraint verifier (`check_constraints` + repair loop) |
| [`scripts/tools/ingest_security_books.py`](scripts/tools/ingest_security_books.py) | One-at-a-time defensive PDF book streamer into `~/.anthos_kb.db` |
| [`Modelfile.anthos_v2`](Modelfile.anthos_v2) | Ollama Modelfile for `anthos-v2:latest` |

### Release Notes, Evaluation Gates & Training (`v2.x → v3.5`)
| Path | Purpose |
|---|---|
| [`MODEL_CARD.md`](MODEL_CARD.md) | Standardized Model Card (Hugging Face YAML metadata, provenance, 5/5 Frontier Mini-Suite, residuals, usage) |
| [`RELEASE_NOTES_v3.5.md`](RELEASE_NOTES_v3.5.md) | `Anthos v3.5-Public` scorecard, weight-vs-system boundary, MLX float32 continuation findings & rollback map |
| [`RELEASE_NOTES_v3.4.md`](RELEASE_NOTES_v3.4.md) | Prior `v3.4-StepDPO` local-only release notes |
| [`PUBLIC_SHIP_CRITERIA.md`](PUBLIC_SHIP_CRITERIA.md) | Pre-registered 5-tier + `ADV-GEN` public deployment ship thresholds |
| [`scripts/eval/verify_anthos_ship.py`](scripts/eval/verify_anthos_ship.py) | 14-check one-command system verification suite |
| [`scripts/eval/frontier_mini_suite.py`](scripts/eval/frontier_mini_suite.py) | 5-benchmark open-source Frontier Mini-Suite (HumanEval+, IFEval, GSM8K, SimpleQA, XSTest) |
| [`scripts/eval/head_to_head_anthos_vs_amy.py`](scripts/eval/head_to_head_anthos_vs_amy.py) | 30-prompt local model-vs-model shootout harness |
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

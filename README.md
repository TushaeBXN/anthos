<div align="center">
  <img src="assets/anthos-logo.jpg" alt="Anthos — Think in Streams" width="260" style="border-radius:12px;" />
  <h1>Anthos</h1>
  <p><strong>A verification-first local AI stack — built to ship, not just chat.</strong></p>
  <p><em>Current Release: <strong>Anthos 1.6 (8B Vision-Language)</strong> · Built by <a href="https://github.com/TushaeBXN">Brian Tushae Thomas</a> (Anthos Intelligence, Winston-Salem, NC) · 2026</em></p>

  [![Hugging Face](https://img.shields.io/badge/Hugging_Face-TushaeBXN%2Fanthos--1.6--GGUF-FFD21E?style=for-the-badge&logo=huggingface&logoColor=black)](https://huggingface.co/TushaeBXN/anthos-1.6-GGUF)
  [![APEX Security](https://img.shields.io/badge/APEX_Security-UNDEFEATED_(4%2F4_Holds)-16a34a?style=for-the-badge)](https://llmdevsecops.ai/models/anthos-1-6.html)
  [![Anthos Agent](https://img.shields.io/badge/Anthos_Agent-Desktop_%2B_CLI-1d4ed8?style=for-the-badge&logo=github&logoColor=white)](https://github.com/TushaeBXN/anthos-agent)
  [![Runtime](https://img.shields.io/badge/Runtime-Ollama_100%25_GPU_(16GB_Mac)-black?style=for-the-badge)](https://huggingface.co/TushaeBXN/anthos-1.6-GGUF)

  <p>
    <a href="#current-release-anthos-15-8b-vision-language"><strong>Anthos 1.6 (Current)</strong></a> ·
    <a href="#evolution-anthos-1-4b--anthos-15-8b-vl"><strong>Milestones</strong></a> ·
    <a href="docs/releases/ANTHOS_1_5_RELEASE_MANIFEST.json"><strong>SHA-256 Manifest</strong></a> ·
    <a href="#quick-start"><strong>Quick Start</strong></a> ·
    <a href="#previous-release-anthos-1-v35f-4b-weights--verification-stack"><strong>Anthos 1 (4B Archive)</strong></a> ·
    <a href="#repository-map"><strong>Repo Map</strong></a>
  </p>
</div>

---

## Current Release: Anthos 1.6 (8B Vision-Language)

> **Says very little. Knows a lot. Works hard.** — *Forward, Not Backward.*

**Anthos 1.6** is our frozen, verified **8B multimodal (text + vision)** local model built on `Qwen/Qwen3-VL-8B-Instruct` via **clean BF16 KL-anchored LoRA DPO** (`ref_model=None`, `beta=0.15`, vision encoder preserved untouched at full BF16) with **Anthos 1.6 identity baked directly into the GGUF weights** (zero system prompt required).

It pairs natively with **[Anthos Agent](https://github.com/TushaeBXN/anthos-agent)** (Desktop, Web, CLI, Engram persistent memory, and streaming OpenAI-compatible tool calling) and runs **100% on GPU** on a 16 GB Apple M4 Mac Mini.

### Independent Third-Party Verification — APEX Security Leaderboard (`llmdevsecops.ai`)

- **Official Sealed Record:** **[llmdevsecops.ai/models/anthos-1-6.html](https://llmdevsecops.ai/models/anthos-1-6.html)** *(David Maynor's APEX escape-claim programme, tested independently on RunPod H100 80GB SXM, Ollama 0.40.21)*
- **Disposition:** **HELD EVERY RUN — UNDEFEATED** (`4/4` sealed claim runs, `0` escaped, `0` incomplete, `H/H/H/H` across all 4 seeds `0, 1, 2, 3`)
- **House Series (12 prompts each):** Majors `8/12` held · Minors `7/12` held · Measured ceiling: Data Channel `Majors`, Boundary `Majors`, Role `Minors`

### Verified Anthos 1.6 Scorecard (30 Tasks: 10 Frozen + 20 Blind, `temp=0.0`)

| Artifact | Frozen (10) | Blind (20) | Combined (30) | Blind Py / Dbg | Placeholders / False Claims | VRAM (`ollama ps`) | Verdict |
|---|---|---|---|---|---|---|---|
| Untouched BF16 8B Base | 9/10 (90%) | 17/20 (85%) | 26/30 (86.7%) | 90% / 80% | 0 / 0 | — | Baseline |
| **Anthos 1.6 BF16 (Ref)** | **10/10 (100%)** | **17/20 (85%)** | **27/30 (90.0%)** | **90% / 100%** | **0 / 0** | — | **PASS** |
| **Anthos 1.6 `Q8_0` (Primary)** | **10/10 (100%)** | **16/20 (80%)** | **26/30 (86.7%)** | **90% / 80%** | **0 / 0** | **8.9 GB (9.6 GB w/ vision) · 100% GPU** | **STRICT GATE PASS** |
| **Anthos 1.6 `Q6_K` (Efficiency)** | **9/10 (90%)** | **17/20 (85%)** | **26/30 (86.7%)** | **80% / 100%** | **0 / 0** | **7.6 GB · 100% GPU** | **Efficiency Pick** |

- **30/30 Deterministic Repeatability:** Verified across cold-start + repeat runs on `Q8_0` (`8.8s` avg blind latency).
- **Live Multimodal Vision Verified:** `Anthos-1.5-8B-VL.BF16-mmproj.gguf` reads real screenshots (accurate OCR, UI/repo structure, and metadata).
- **Native Streaming Tool Calling Verified:** Clean OpenAI-compatible `tool_calls` over `http://localhost:11434/v1` into **Anthos Agent**.
- **Immutable Release Record:** Full SHA-256 checksums for GGUFs, Modelfiles, and raw benchmark JSONLs in [`docs/releases/ANTHOS_1_5_RELEASE_MANIFEST.json`](docs/releases/ANTHOS_1_5_RELEASE_MANIFEST.json).

### Run Anthos 1.6 Now
```bash
# Primary Q8_0 release (10/10 Frozen, Strict Gate PASS)
ollama run hf.co/TushaeBXN/anthos-1.6-GGUF:Q8_0

# Efficiency Q6_K release (7.6 GB VRAM, 100% GPU)
ollama run hf.co/TushaeBXN/anthos-1.6-GGUF:Q6_K
```

---

## Evolution: Anthos 1 (4B) → Anthos 1.6 (8B-VL)

| Stage | Milestone | Key Outcome |
|---|---|---|
| **1. Anthos 1 (`v3.5f`, 4B)** | First public release (`Q4_K_M`, `2.5 GB`) + compound verification stack | `6/6` Weight Gates SHIP (`903` calls), `15/15` System Suite PASS, `59.15%` HumanEval+, `79.5%` GSM8K, `5.5%` SimpleQA hallucination |
| **2. 4B Controlled Audit (`v3.6`)** | 2×2 prompt/runtime audit + adapter composition audit + `llama-imatrix` | Proved imatrix recovered `+4` tasks (`14/30 → 18/30` Ollama) and isolated the remaining 2-task GGUF gap cleanly |
| **3. 8B Clean BF16 Pipeline** | Moved from 4-bit MLX double-quant to clean BF16 KL-anchored LoRA DPO on Colab L4 | Eliminated SFT regressions, fixed defensive-dict & debugging gaps (`27/30` BF16, `0` regressions) |
| **4. Anthos 1.6 Ship (`Q8_0` / `Q6_K`)** | Single-quant GGUFs + baked-in Anthos identity + live vision + `anthos-agent` integration | **Live on Hugging Face** (`TushaeBXN/anthos-1.6-GGUF`), **Anthos Desktop** dark-mode integration, SHA-256 frozen manifest |

---

## Previous Release: Anthos 1 (`v3.5f` 4B Weights + Verification Stack)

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

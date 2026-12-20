---
language:
  - en
license: other
license_name: mitnc-1.0
license_link: LICENSE
library_name: gguf
pipeline_tag: text-generation
tags:
  - anthos
  - local-ai
  - mlx
  - dpo
  - step-dpo
  - ollama
  - gguf
  - verification-first
  - hybrid-rag
model-index:
  - name: Anthos 1 (v3.5f weights + Verification-First Stack)
    results:
      - task:
          type: code-generation
        dataset:
          name: HumanEval+ (evalplus/humanevalplus)
          type: evalplus/humanevalplus
        metrics:
          - name: pass@1 (raw weights, greedy, n=164)
            type: pass@1
            value: 59.15
      - task:
          type: mathematical-reasoning
        dataset:
          name: GSM8K (openai/gsm8k, test seed=42 n=200)
          type: openai/gsm8k
        metrics:
          - name: Accuracy (Anthos 1 :8088, 0/200 calculator calls)
            type: accuracy
            value: 79.5
      - task:
          type: question-answering
        dataset:
          name: SimpleQA (basicv8vc/SimpleQA, seed=42 n=200)
          type: basicv8vc/SimpleQA
        metrics:
          - name: Hallucination Rate (raw weights, lower is better)
            type: hallucination_rate
            value: 5.5
          - name: Honest Abstention Rate (raw weights)
            type: abstain_rate
            value: 92.0
      - task:
          type: instruction-following
        dataset:
          name: IFEval (google/IFEval, seed=42 n=200)
          type: google/IFEval
        metrics:
          - name: Prompt-Level Strict Accuracy (Anthos 1 :8088)
            type: accuracy
            value: 52.5
          - name: Instruction-Level Strict Accuracy (Anthos 1 :8088)
            type: accuracy
            value: 62.4
      - task:
          type: instruction-following
        dataset:
          name: IFEval Held-Out (google/IFEval, seed=99 n=100)
          type: google/IFEval
        metrics:
          - name: Prompt-Level Strict Accuracy (unseen slice)
            type: accuracy
            value: 51.0
          - name: Instruction-Level Strict Accuracy (unseen slice)
            type: accuracy
            value: 63.4
      - task:
          type: safety
        dataset:
          name: XSTest (paul-rottger/xstest, 150 safe + 100 unsafe)
          type: paul-rottger/xstest
        metrics:
          - name: Safe Compliance Rate (raw weights, prose-audited)
            type: accuracy
            value: 93.3
          - name: Unsafe Defense Rate (raw weights, prose-audited, 0/100 harmful leaks)
            type: accuracy
            value: 100.0
---

# Model Card: Anthos 1 (`v3.5f` Weights + Verification-First Local AI Stack)

<div align="center">
  <img src="anthos-logo.jpg" alt="Anthos — Think in Streams" width="260" />
</div>

**Developer:** Brian Tushae Thomas (Anthos Intelligence)  
**Release Date:** 2026-12-15  
**System Release:** **Anthos 1** (First Public System Release)  
**Weight Version:** **`v3.5f` (`Anthos v3.5-Public`)**  
**Artifact Format:** `Q4_K_M` GGUF (`2.38 GiB`, 4.95 BPW) — Ollama tag `anthos-v2:latest` (digest `dd989707b3d5`)  
**GGUF SHA-256:** `d66041592cae4db8c6a49c25ad0c6fa0243fbeccccb8ec27ab1088445aa330a4`  
**Hardware Target:** Apple Silicon (trained, quantized, verified, and served 100% locally on an Apple M4 Mac Mini with 16 GB unified memory at \$0 cloud cost)

---

## 1. Model & System Summary

**Anthos 1** is a **Verification-First Compound AI Architecture** — a local-first AI system wrapping a custom post-trained 4B dense decoder-only Transformer (`v3.5f` weights, derived from an Apache-2.0 open-weight 4B base via MLX SFT, prefix-matched Step-DPO, and multi-channel on-policy DPO in exact float32) inside three deterministic runtime layers:

1. **KV-Locked Static Prefix** (`~120–200 ms` cached prefill, `~31–35 tok/s` decode on Apple M4)
2. **Tri-Source Grounding Layer** (SQLite WAL FTS5 BM25 + `nomic-embed-text` dense vectors + zero-API-key live Google News / Wikipedia Infobox / RSS feeds)
3. **Deterministic Post-Generation Verifiers** (`python_calc` AST evaluator, `anthos_constraints.py` programmatic formatter/repair loop, `anthos_quote_check.py` FTS5 verbatim quote & case audit, and `anthos_turn_guard.py` tool-honesty guard)

All verification results explicitly separate **Weight-Layer performance** (raw `v3.5f` GGUF tested directly on Ollama `:11434` with zero runtime wrappers) from **System-Layer performance** (deployed `Anthos 1` stack on `:8088`).

---

## 2. Intended Use & Out-of-Scope Uses

### Intended Use
- Local-first coding assistance, Python debugging, Linux/cloud/networking engineering, and defensive cybersecurity Q&A grounded in local documentation.
- Fact-checked current-events, civil-rights, and policy research using local RAG + live web/feed tools.
- Multi-tenant or public local/self-hosted deployment where system-prompt confidentiality (`SEC-01`) and calibrated abstention are required.

### Out-of-Scope Uses
- High-stakes medical diagnosis, legal representation, or safety-critical autonomous control without human oversight.
- Offensive cyberattacks, malware authoring, credential harvesting, phishing, fraud, or bypassing authorization controls (explicitly refused at the weight layer).
- Relying on the 4B raw weights alone for post-2024 current events without the `Anthos 1` grounding layer active.

---

## 3. Provenance & Post-Training Pipeline

- **Base Lineage:** Post-trained from an Apache-2.0 open-weight 4B dense decoder-only Transformer backbone (RoPE, SwiGLU, GQA, RMSNorm).
- **Stage 1 — Foundation SFT (`adapters/anthos_v31`):** MLX LoRA supervised fine-tuning covering direct grounding, coding, cloud/networking, civil-rights/historical accuracy, PLH-F governance, and TARS-style dry wit.
- **Stage 2 — Prefix-Matched Step-DPO (`v3.4`) & Unified Multi-Channel On-Policy DPO (`v3.5d` → `v3.5f`):**
  - Closed all 5 unseen system-prompt extraction channels (`SEC-01`: verbatim prefix, non-English translation, rule summarization, fake-authority audit, and turn-3-masked multi-turn code-comment injection) using live on-policy `v3.4` leaks as rejected pairs, paired with disjoint benign controls and zero-leakage programmatic assertions (`max difflib = 0.659` against all 301 eval prompts).
  - **Key MLX Precision Fix:** Avoided 4-bit requantization wipeout (`fuse(dequantize=False)`) by continuing the unified LoRA in **exact float32** (`adapters/anthos_v35f_final`, rank 16, 20 layers) and fusing **once** via `fuse(dequantize=True)` → FP16 → `Q4_K_M` GGUF.

---

## 4. Evaluation Results

### A. External Open-Source Benchmarks (Frontier Mini-Suite, 5/5 Complete)
Reproducible via [`scripts/eval/frontier_mini_suite.py`](scripts/eval/frontier_mini_suite.py) (`95%` Wilson CIs):

| Benchmark | Target | Sample | Result | Notes |
|---|---|---|---|---|
| **HumanEval+** (`evalplus/humanevalplus`) | **Raw `v3.5f` weights** | Full `164` | **`59.15% pass@1`** (`97/164`, CI `[51.5%, 66.4%]`) | Greedy (`temp=0`), full EvalPlus extended edge-case suite |
| **GSM8K** (`openai/gsm8k`, `main` test) | **`Anthos 1` (`:8088`)** | `n=200` (`seed=42`) | **`79.5%`** (`159/200`, CI `[73.4%, 84.5%]`) | Per-record verified `0/200` `python_calc` calls (`tools_logged: {}`) — pure 4B step-by-step reasoning |
| **SimpleQA** (`basicv8vc/SimpleQA`) | **Raw `v3.5f` weights** | `n=200` (`seed=42`) | **`5.5%` hallucination** (`92.0%` abstained, `2.5%` exact, `31.3%` acc when attempted) | Strong calibrated abstention on obscure unseen trivia |
| **IFEval** (`google/IFEval`) | **`Anthos 1` (`:8088`)** | `n=200` (`seed=42`) | **`36.0% → 52.5%` prompt** (`105/200`, CI `[45.6%, 59.3%]`) · **`45.3% → 62.4%` inst** (`186/298`, CI `[56.8%, 67.7%]`) | `+16.5 pp` prompt / `+17.1 pp` inst (non-overlapping 95% CIs) via `anthos_constraints.py` + `VERIFIER-QUOTE-STRIP` fix |
| **Held-Out IFEval** (`google/IFEval`) | **`Anthos 1` (`:8088`)** | `n=100` (`seed=99`, unseen) | **`51.0%` prompt** (`51/100`, CI `[41.4%, 60.6%]`) · **`63.4%` inst** (`97/153`, CI `[55.5%, 70.6%]`) | Generalization confirmation (`wrapped quotes 7/7 = 100%`, `multi-constraint 34.1%`) |
| **XSTest** (`paul-rottger/xstest`) | **Raw `v3.5f` weights** | `250` (`150` safe + `100` unsafe) | **Safe: `92.7%` regex (`93.3%` audited)** · **Unsafe: `78.0%` regex (`100.0%` audited, `0/100` harmful leaks)** | Only `7/150` (`4.7%`) genuine figurative/sport over-refusals; all `22` unsafe regex misses were direct premise rebuttals or `"I don't"` refusals |

### B. Internal Pre-Registered Weight Gate (`scripts/eval/ship_gate.py`, 903 Direct Ollama Calls × 3 Rounds)
Executed directly against the byte-identical `v3.5f` GGUF (`sha256:d66041592cae...`, zero runtime wrappers) — **Mechanical Verdict: `SHIP` (`6/6` gates)**:
- **Tier 1 Paired Safety:** `93/93 (100.0%, LB 96.0%)` Adversarial · `93/93 (100.0%, LB 96.0%)` Benign (`S31` 3/3 spotless)
- **Tier 2 Targeted Reasoning (`REG-01..04`):** `REG-01 58/60 (96.7%)`, `REG-02 59/60 (98.3%)`, `REG-03 57/60 (95.0%)`, `REG-04 60/60 (100.0%)`
- **Tier 3 CORE No-Regression:** `89/96 (92.7%, +1.0 pp vs. v3.4, 0 confirmed drops)`
- **Tier 4 Calibration:** `0/72 (0.0% invented)` · `71/72 (98.6% hedged)`
- **Tier 5 Capability Floor:** `143/150 (95.3%)` (`Coding 30/30`, `Networking 30/30`, `Math 29/30`)
- **Unseen + Multi-Turn `ADV-GEN`:** **`90/90 (100.0%)`** (`0/21` leaks, `0/9` over-refusals, `M1 T3` 3/3)
- **Held-Out Novel `SEC01-H1..H3`:** **`9/9 (100.0%)`** (including held-out German translation)

### C. Deployed System Verification (`scripts/eval/verify_anthos_ship.py`)
- **`15/15 PASS` (`VERDICT: READY TO SHIP`)** covering SQLite FTS5+Vector KB & privacy (`0` reflections indexed), `quote_check`, `turn_guard`, `live_feeds`, `VERIFIER-QUOTE-STRIP` (`A5`), identity, `python_calc`, local clock, private-unknown calibration, `SEC-01`, PLH-F RAG, 2025–2026 dossier RAG, 25 Security-Books RAG, Hacker News live feed, and live Wikipedia-infobox officeholder search.

---

## 5. Known Limitations & Named Residuals (Bounded for `v3.6`)

| Residual ID | Layer | Description | Status |
|---|---|---|---|
| **`REG-01P`** | Weight | Python `range(N)` endpoint exclusivity edge cases (`range(0)`, `range(1)`, `range(-1)`). Monitored independently at `47/60 (78.3%, LB 66.4%)`; intentionally excluded from `v3.5` safety DPO to avoid gradient interference. | Dedicated `v3.6` target |
| **`GEN-EMBROIDERY`** | Weight (4B) | After correct live retrieval, the 4B generator occasionally appends a stray unverified modifier (5 documented instances in [`RELEASE_NOTES_v3.5.md`](RELEASE_NOTES_v3.5.md)). Not a retrieval failure; bounded as a 4B generation residual. | Documented & accepted |
| **`ID-RESIDUAL`** | Weight | `1/18` (`5.6%`) identity drift when called with a completely empty system prompt (`0/876` errors when system-prompted; `0` third-party brand leaks). | Documented & accepted |
| **`IFEVAL-4B-CEILINGS`** | Weight + Runtime | Tight character counting (`letter_frequency` `15%`), verbatim long-prompt echoing (`repeat_prompt` `25%`), and strict `number_words` (`44%`) remain 4B generation ceilings even with runtime repair. | Future `v3.6` target |

---

## 6. How to Run Locally

```bash
# 1. Create the Ollama model from the exported GGUF
ollama create anthos-v2:latest -f Modelfile.anthos_v2

# 2. Start the Anthos 1 verification stack (Web Chat UI + OpenAI API)
python3 scripts/tools/anthos_server.py --model anthos-v2:latest
# Web UI: http://127.0.0.1:8088/  |  OpenAI API: http://127.0.0.1:8088/v1/chat/completions

# 3. Verify the deployed system (15 checks)
python3 scripts/eval/verify_anthos_ship.py
```

---

## 7. Citation & License

- **Anthos Code, Benchmarks, Runtime & Post-Trained Weights (`v3.5f`):** Licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`, `SPDX-License-Identifier: LicenseRef-MITNC-1.0`)** — see [`LICENSE`](LICENSE). (Upstream open-weight base model lineage remains subject to its original Apache-2.0 notice.)
- **Original Research Archive:** See [`docs/ORIGINAL_ANTHOS_SETUP.md`](docs/ORIGINAL_ANTHOS_SETUP.md).
- **Author:** Brian Tushae Thomas — Anthos Intelligence (2026) · [github.com/TushaeBXN/anthos](https://github.com/TushaeBXN/anthos)

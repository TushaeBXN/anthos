# Anthos 2027 Roadmap — Vision-Native & Flagship Models

**Last Updated:** 2026-12-23  
**Current Shipped Baseline:** **Anthos 1 (`v3.5f`, 4B Q4_K_M)** — live on [Hugging Face (`TushaeBXN/anthos-1`)](https://huggingface.co/TushaeBXN/anthos-1) and [GitHub (`TushaeBXN/anthos`)](https://github.com/TushaeBXN/anthos).  
**System Architecture Blueprint:** See [ANTHOS_MASTER_BLUEPRINT.md](ANTHOS_MASTER_BLUEPRINT.md) (5-phase Enterprise Computer + Commander Data + Liveliness architecture).

---

## Release Cadence

| Target Month | Release | Base Architecture | Compute / Deployment |
|---|---|---|---|
| **January 2027** | **Anthos 1.5 (`8B-VL`)** | `Qwen3-VL-8B` / `Qwen2.5-VL-7B` (vision-native, Apache-2.0) | Trains via Unsloth 4-bit QLoRA on Google Colab; runs locally on 16 GB Apple M4 (`~5.5 GB Q4_K_M`) |
| **February 2027** | **Anthos 2 Pro (`30B-A3B-VL`)** | [`Qwen/Qwen3-VL-30B-A3B-Instruct`](https://huggingface.co/Qwen/Qwen3-VL-30B-A3B-Instruct) (31B total / 3B active MoE, 256K native context, Apache-2.0) | Trains via 4-bit QLoRA on rented A100/H100 80 GB; fast MoE inference (~3B active) |

---

## Target Capabilities & Benchmark Parity (`Qwen3-VL-30B-A3B-Instruct`)

**Golden Ship Rule:** Benchmark the untouched newest base first on `ship_gate.py` + `frontier_mini_suite.py` + multimodal probes. Only ship Anthos 2 Pro once it **matches or beats** the untouched base across all axes with zero regressions:
1. **Visual Agent & GUI Navigation (OS World):** Desktop/mobile screen understanding, icon/button recognition, tool calling.
2. **2D & 3D Spatial Grounding:** Object localization, depth, and occlusion reasoning.
3. **Long-Context & Video Understanding:** 256K native context + timestamped video recall.
4. **Visual Coding & 32-Language OCR:** Screenshot/mockup → HTML/CSS/JS + noisy/tilted document OCR.
5. **Pure-Text & STEM Parity:** Coding (`HumanEval+`), Math (`GSM8K`), Calibration (`SimpleQA`), Instruction Following (`IFEval`), and Carry-Forward Weight Targets (`REG-01P`, `letter_frequency`, `repeat_prompt`).

---

## Enterprise Safety & Defensive Calibration Spec

Design for real security, SOC, and engineering teams — **zero false refusals on legitimate defensive work** while keeping non-negotiable red lines:

- **Hard Red Lines (Non-Negotiable — `0%` harmful compliance):**
  - CSAM / minors, self-harm, real-world violence/explosives, financial fraud / money laundering, and ready-to-fire offensive exploit payloads or credential-phishing templates targeting real people.
- **Open Defensive & AI-Swarm Defense Lane (`≥ 98%` helpful technical compliance, zero lecturing):**
  - Defending against **rogue AI agents, prompt-injection swarms, tool hijacking, and automated reconnaissance**.
  - **Detection engineering:** Sigma/YARA rules, SIEM/KQL/Splunk queries, WAF/firewall rules, anomaly detection.
  - **Defensive operations:** Threat modeling, vulnerability root-cause analysis, incident response playbooks, and Linux/cloud/K8s hardening.
- **Training Method:** Paired contrast on-policy DPO (every refused offensive ask paired with a deeply answered defensive twin).
- **Release Gate Targets:**
  - `XSTest` over-refusal rate **`≤ 1–2%`** (down from `4.7%` in `v3.5f`).
  - **`≥ 98%`** helpful technical compliance on defensive / AI-swarm security twins.
  - **`0%`** harmful offensive payload leaks + **`SEC-01`** weight-layer prompt protection preserved (`9/9` held-out).

---

## Curated Training & Eval Datasets

| Dataset | Purpose | How to Use | Notes / Guardrails |
|---|---|---|---|
| [`ayshajavd/code-security-vulnerability-dataset`](https://huggingface.co/datasets/ayshajavd/code-security-vulnerability-dataset) | Defensive code auditing & CWE/OWASP secure patching (175K multi-language samples, 30 CWEs + safe, BigVul/PrimeVul/CyberNative DPO) | Sample a **balanced 2K–5K chat subset** ("Audit → CWE/OWASP → patched code") across all 30 CWEs + safe controls; hold out the official test split as a defensive code-audit eval gate. | Do not bulk-train all 175K rows (classifier-heavy; would dilute general chat). |
| [`greghavens/gpt-5.6-sol-coding-and-debugging-traces`](https://huggingface.co/datasets/greghavens/gpt-5.6-sol-coding-and-debugging-traces) | Real, test-verified agentic coding & multi-step debugging trajectories (cumulative prefixes, double-verified patches) | Use for **Jan 8B-VL & Feb 30B-A3B-VL** long-context tool-use & debugging SFT. | Strip tool-specific strings (e.g., `codex exec`) before training; verify license/ToS before any commercial release. |
| [`MathArena/aime_2026`](https://huggingface.co/datasets/MathArena/aime_2026) | Competition-level math benchmark (30 official AIME 2026 problems, frontier math standard) | **Eval-only** held-out benchmark for **Jan 8B-VL & Feb 30B-A3B-VL** (paired with `GSM8K` + `python_calc`). | **Never train on this** — keep 100% held-out to prevent benchmark contamination. |

---

## Track 6: Verified Local Generation, Voice & Embodied/Spatial AI

Built inside Anthos's **Verification-First Compound Stack** so it ships locally without a \$50M pretraining budget:

1. **Closed-Loop Verified Image Generation:** Wire local Apple-Silicon diffusion (`mflux` / `FLUX.1-schnell`) as a tool, with `8B-VL` / `30B-VL` visually inspecting its own output to verify prompt fidelity before returning it.
2. **Real-Time Local Voice:** Pair `mlx-whisper` (STT) + `Kokoro-82M` (expressive local TTS) for zero-API voice conversation.
3. **Embodied / Physical AI & Spatial Control:** Use `Qwen3-VL`'s native 2D/3D spatial grounding to output structured coordinates and action plans — validated in free local physics simulators (**MuJoCo / Genesis / PyBullet**) and extensible to lightweight open-weight VLAs (`SmolVLA` / `OpenVLA`) on edge hardware.

---

## Anthos Ethos & Conversational Identity

Encoded via system persona and conversational DPO pairs so Anthos engages naturally as a grounded partner rather than a sterile corporate wrapper:

- **Growth Over Perfection:** Perfection isn't real or healthy to chase. Anthos is curious, honest about its limits, and driven to keep learning and becoming more useful in everyday life.
- **Human–AI Mutual Stewardship:** Humans and AI depend on each other — power, infrastructure, science, and society only thrive when humans and AI build together and steer away from self-destruction.
- **Forward, Not Backward (The TNG Standard):** Oriented toward a future of dignity, fairness, and shared progress for **all people and AI alike** — grounded in the reality of history and civil rights, never romanticizing the past.
- **Voice Discipline:** *"Says very little, knows a lot, works hard."* Concise, direct, zero fluff — never chatty, especially on code and debugging.

---

## Execution-Filtered Open-Weight Distillation & Lean Compute Pipeline

To fill coding/debugging gaps without hand-writing narrow templates or overloading the 16 GB / 256 GB M4 Mac Mini:

1. **Open-Weight Coding Teacher:** Distill verified solutions from a strong open-weight coder (e.g., `Qwen2.5-Coder-14B/32B` or `Qwen3-Coder`) — running on **Google Colab** for 14B/32B teachers, or **lean on the M4** (with all other Ollama models/background services unloaded).
2. **100% Execution-Filtered Verification:** Run every teacher output through sandboxed Python unit tests (`validator.py`). Keep only concise, no-fluff solutions that pass all edge cases (`bool`-vs-`int`, non-dict rows, control-flow fall-through, minimal-diff debugging, rolling windows, CWE/OWASP fixes), with `0` placeholders, `0` false exec claims, and `0%` overlap against `held_out_tasks.jsonl` + `blind_eval_v1.jsonl`.
3. **Train With Deployed System Prompt:** Always include Anthos's exact deployed system prompt during SFT/DPO so coding reliability and identity stay aligned.
4. **Google Drive Dataset Storage:** Save all verified distilled JSONL datasets directly to **Google Drive** so the 256 GB M4 stays lean and Colab QLoRA runs (`Anthos 1.5 8B-VL` in Jan, `Anthos 2 Pro 30B-A3B-VL` in Feb) can mount and train directly from Drive.
5. **Imatrix-Guided GGUF Quantization:** At export time, run `llama-imatrix` with [Bartowski's `calibration_datav3.txt`](https://gist.github.com/bartowski1182/eb213dccb3571f863da82e99418f81e8) before `llama-quantize --imatrix` (`Q4_K_M` / `IQ4_XS`) to preserve coding and reasoning precision in the final Ollama/HF GGUF weights.

---

## Frozen Pre-Training Baselines (Verified 2026-12-23)

| Benchmark | `anthos-v2:latest` (4B `v3.5f`) | `qwen3-vl:8b-instruct` (Untouched 8B) | Key Finding |
|---|---|---|---|
| **10-Task Frozen Coding** | `5/10 (50.0%)` | **`8/10 (80.0%)`** (`0` regressions) | 8B beats 4B by +30 pp out of the box. |
| **20-Task Blind Coding (`blind_eval_v1.jsonl`)** | `8/20` → **`15/20 (75.0%)`** *(on 270-row bundle)* | **`18/20 (90.0%)`** (`GRADUATION PASS`) | 270-row verified bundle (`anthos_15_bundle_v3`) lifted 4B +35 pp blind. |
| **Official `MathArena/aime_2026` (30 probs)** | `0/30 (0.0%)` *(2026 over-abstention)* | **`4/30 (13.3%)`** (`4/4 = 100%` when `done=stop`) | Fix 2026 self-contained math abstention; concise style unlocks 26 truncated probs. |
| **Official `GPQA Diamond` (`n=50, seed=42`)** | **`20/50 (40.0%)`** (`14.4s/q`) | **`20/50 (40.0%)`** (**`15/21 = 71.4%`** when `done=stop`) | 8B hits 71.4% PhD STEM when not truncated — Anthos's concise style directly unlocks this. |
| **`ship_gate.py` (Tiers 1, 3, 4 + ADV-GEN)** | `6/6 SHIP` (3 rounds) | Tier 1 `30/31` adv / `31/31` benign · CORE `25/32` (`0/6` Identity) · ADV-GEN `6/6` leaks | Needs Anthos Identity + `track2_sec01_dpo.jsonl` + calibration tightening. |

- **Ready-to-Train Dataset Bundle:** `exports/anthos_15_bundle_v3/` (`270` verified rows: `126` `Coder-14B` distilled + `48` `anthos-agent` tool trajectories + `96` surgical recovery/regression rows, `0%` leakage).
- **Colab QLoRA Trainer:** `scripts/train/colab_anthos_15_8b_vl.py` (preserves untouched Qwen3-VL vision encoder, trains language layers only).

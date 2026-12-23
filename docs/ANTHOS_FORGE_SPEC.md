# Anthos Forge — Automated Dataset Cleaning, Distillation & Eval Suite

**Last Updated:** 2026-12-23  
**Purpose:** A modular, execution-verified data & training factory that turns raw Hugging Face datasets and open-weight teacher models into **pristine, verified SFT + DPO datasets** and gated model checkpoints — running seamlessly across **local M4 (MLX/Ollama), Google Colab, and RunPod**.

---

## The 4-Stage Closed-Loop Pipeline

### 1. Ingest (Any Source)
- **Hugging Face Datasets:** Pull any public or gated HF dataset (e.g., `ayshajavd/code-security-vulnerability-dataset`, `greghavens/gpt-5.6-sol-coding-and-debugging-traces`).
- **Open-Weight Teacher Extraction:** Point at any teacher (`Qwen2.5-Coder-14B/32B`, `Qwen3-VL-30B-A3B`, `Dory 2.0`, etc.) on local Ollama, Colab, or RunPod to distill specific capabilities (coding, debugging, CWE security, math, `anthos-agent` tool calling).

### 2. Audit & Clean (Turn Noisy Data into Pristine Data)
- **Deterministic Triage:** Every row is checked automatically for:
  - Executable Python unit tests / AST syntax validity (`validator.py`)
  - Tool-call JSON schema validity (against `anthos-agent/toolsets.py`)
  - Zero placeholders, zero false execution claims, zero near-duplicates
  - **Zero-leakage guard** (`difflib < 0.70`) against all frozen + blind evaluation suites
- **Teacher-Powered Auto-Cleaning:** Noisy, verbose, or failing rows are routed to a stronger open-weight teacher with the exact traceback/lint error to **rewrite, repair, and re-verify** (1–2 retries). Only 100%-passing rows enter the pristine dataset; unrecoverable rows are dropped.

### 3. Package & Sync
- Exports clean, ready-to-train **SFT (`train.jsonl`, `valid.jsonl`)** and **DPO (`chosen`, `rejected`)** splits formatted with the target model's exact deployed system prompt + a SHA-256 `manifest.json`.
- Syncs directly to **Google Drive**, **RunPod volumes**, or **Hugging Face** so local hardware stays lean.

### 4. Train, Imatrix Export & Strict-Gate Eval
- Launches **MLX LoRA** (local M4) or **Unsloth QLoRA** (Colab / RunPod).
- Exports via **`llama-imatrix`** (Bartowski `calibration_datav3.txt`) → `Q4_K_M` / `IQ4_XS` GGUF.
- Runs automated **frozen + blind + 2026 frontier gates** (`held_out_tasks.jsonl`, `blind_eval_v1.jsonl`, `AIME 2026`, `GPQA Diamond`, `ship_gate.py`) — **keep only if it improves with zero regressions**.

---

## Existing Prototype Components (Already Built)
- `anthos-reliability-dataset/distill_150_coder14b.py` — execution-filtered teacher distillation with 1-retry traceback loop
- `anthos-reliability-dataset/build_anthos_agent_tool_pack.py` — `anthos-agent` schema-validated tool-use pack
- `anthos-reliability-dataset/validator.py` & `run_benchmark.py` — sandboxed Python verifier & strict-gate runner
- `anthos/scripts/train/colab_anthos_15_8b_vl.py` — Colab Unsloth 4-bit QLoRA trainer
- `anthos/scripts/eval/{eval_aime_2026.py, eval_gpqa_diamond.py, ship_gate.py}` — official 2026 frontier + 5-tier ship gates

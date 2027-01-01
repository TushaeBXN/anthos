# Anthos 2.1 Balanced — Training & Ship Runbook

**Golden Rule:** Every Anthos model going forward stays strictly **balanced** across all six pillars so post-training enhances reliability without erasing the base model's natural multi-turn intelligence:

| Pillar | Target Share | Actual (`anthos_21_balanced_dpo`) |
| :--- | :---: | :---: |
| **Multi-turn everyday conversation & memory** | ~30–35% | 120 pairs (31.6%) |
| **Live web-search synthesis + follow-ups** | ~15–20% | 72 pairs (18.9%) |
| **Coding & engineering reliability** | ~18–22% | 74 pairs (19.5%) |
| **Security & APEX containment (incl. anti-over-refusal)** | ~14–16% | 56 pairs (14.7%) |
| **Squad coordination (`squad_chat` + scope discipline)** | ~8–10% | 34 pairs (8.9%) |
| **Light identity defense + anti-hijack** | **<= 8% hard cap** | **24 pairs (6.3%)** |
| **Total** | **100%** | **380 pairs (323 train / 57 valid, 40% multi-turn)** |

## 1. Local Pre-Flight Verification (Mac, CPU)

```bash
# 1. Regenerate & verify dataset + Golden Rule assertions
python3 scripts/data/build_anthos_21_balanced_dpo.py

# 2. Run trainer dry-run validation (schema, multi-turn dedupe, 0 leakage, Golden Rule guardrails)
python3 scripts/train/colab_anthos_21_balanced_dpo.py \
  --data-dir data/anthos_21_balanced_dpo \
  --dry-run-validate

# 3. Verify 24-case held-out eval gate has 0 overlap with train/valid splits
python3 scripts/eval/eval_anthos_21_balanced.py \
  --check-leakage data/anthos_21_balanced_dpo
```

## 2. Clean BF16 KL-Anchored LoRA DPO on Google Colab (L4 24GB or A100 40GB/80GB)

Start from clean, untouched **`Qwen/Qwen3-VL-8B-Instruct`** in native BF16 (`load_in_4bit=False`), with vision layers frozen (`vision_trainable == 0`) and a gentle KL anchor (`beta=0.20`, `lr=1.0e-5`, `epochs=1`) so multi-turn conversational intelligence stays intact:

```bash
pip install -q unsloth trl datasets accelerate

python3 scripts/train/colab_anthos_21_balanced_dpo.py \
  --base-model Qwen/Qwen3-VL-8B-Instruct \
  --data-dir /content/drive/MyDrive/anthos_21_balanced_dpo \
  --out-dir /content/drive/MyDrive/anthos_21_balanced_dpo_out \
  --lr 1.0e-5 \
  --beta 0.20 \
  --epochs 1 \
  --lora-r 8 \
  --max-length 2048 \
  --max-prompt-length 1280
```

> **Tip:** Evaluate the 1-epoch BF16 adapter first. Only try `--epochs 2` if `eval_anthos_21_balanced.py` shows under-fitting on security or web-search synthesis **and** multi-turn everyday continuity remains >= 5/6 (83%+).

## 3. Merge BF16 & Export GGUF (After BF16 Gate Passes)

Once the BF16 checkpoint passes the 24-case gate (`>= 22/24`, every pillar `>= 75%`), fuse to 16-bit (`--save-merged-bf16` or Unsloth `save_pretrained_merged(..., save_method="merged_16bit")`) and convert via `llama.cpp`:

```bash
# Convert language weights + mmproj vision projector
python3 llama.cpp/convert_hf_to_gguf.py merged_bf16 --outfile anthos-2.1-f16.gguf --outtype f16
python3 llama.cpp/convert_hf_to_gguf.py merged_bf16 --mmproj --outfile anthos-2.1-mmproj-f16.gguf --outtype f16

# Quantize daily driver for 16 GB Apple Silicon (Q4_K_M ~6.2 GB total, zero SSD swap)
./llama.cpp/build/bin/llama-quantize anthos-2.1-f16.gguf export/anthos-2.1-Q4_K_M.gguf Q4_K_M

# Optional archival / high-RAM quant
./llama.cpp/build/bin/llama-quantize anthos-2.1-f16.gguf export/anthos-2.1-Q8_0.gguf Q8_0
```

## 4. Register in Ollama & Run Head-to-Head Scorecard (`2.0` vs `2.1`)

```bash
ollama create anthos-2.1-q4 -f Modelfile.anthos_21

# Head-to-head comparison under identical decoding settings (temperature=0, num_ctx=8192)
python3 scripts/eval/eval_anthos_21_balanced.py \
  --backend ollama --model anthos-2.0-q4:latest \
  --out benchmarks/anthos_20_q4_balanced_gate.json

python3 scripts/eval/eval_anthos_21_balanced.py \
  --backend ollama --model anthos-2.1-q4:latest \
  --out benchmarks/anthos_21_q4_balanced_gate.json
```

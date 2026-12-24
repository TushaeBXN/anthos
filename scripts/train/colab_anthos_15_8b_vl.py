#!/usr/bin/env python3
"""Google Colab clean BF16 LoRA SFT trainer for Anthos 1.5 (Qwen/Qwen3-VL-8B-Instruct).

Follows the controlled Step 4 recovery spec:
  - Clean BF16 base loading (`load_in_4bit=False`, `dtype=torch.bfloat16`)
  - Pre-flight GPU check (verifies CUDA + BF16 support + >= 22 GB VRAM before loading)
  - LoRA SFT on language layers only (vision encoder frozen)
  - Checkpoint-resume support (`--resume-from-checkpoint`)
  - Saves LoRA adapter, tokenizer, training config, random seed, dataset manifest, and metrics
  - Does NOT auto-merge adapters or export GGUF (evaluate the BF16 checkpoint first!)

Usage on Google Colab (L4 24GB or A100 40GB/80GB):
  1. pip install -q unsloth trl datasets accelerate
  2. Upload `exports/bf16_120_python_reliability/` to `MyDrive/bf16_120_python_reliability/`
  3. python3 colab_anthos_15_8b_vl.py \
       --data-dir /content/drive/MyDrive/bf16_120_python_reliability \
       --out-dir /content/drive/MyDrive/anthos_15_bf16_sft_out
"""
from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path


def preflight_gpu_check(min_vram_gb: float = 22.0) -> dict:
    import torch

    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU is required for clean BF16 8B LoRA SFT (no GPU detected).")
    if not torch.cuda.is_bf16_supported():
        sys.exit("ERROR: Current GPU does not support native BF16. Switch Colab runtime to L4 (24GB) or A100.")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    if vram_gb < min_vram_gb:
        sys.exit(
            f"ERROR: GPU '{props.name}' has {vram_gb:.1f} GB VRAM (< {min_vram_gb:.0f} GB required for clean BF16 8B). "
            "Switch Colab runtime to L4 (24GB) or A100 (40GB/80GB)."
        )
    info = {"gpu_name": props.name, "vram_gb": round(vram_gb, 2), "bf16_supported": True}
    print(f"[Pre-Flight PASS] GPU={info['gpu_name']} | VRAM={info['vram_gb']} GB | BF16=True", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser(description="Clean BF16 LoRA SFT for Anthos 1.5 (Qwen/Qwen3-VL-8B-Instruct).")
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--data-dir", required=True, help="Folder containing train.jsonl, valid.jsonl, and optional manifest.json")
    ap.add_argument("--out-dir", required=True, help="Output folder (e.g., on Google Drive)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--resume-from-checkpoint", default="", help="Optional checkpoint directory to resume from")
    args = ap.parse_args()

    # 1. Pre-flight GPU & BF16 check BEFORE loading the 8B model
    gpu_info = preflight_gpu_check(min_vram_gb=22.0)

    import torch
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel

    data_dir = Path(args.data_dir)
    train_file = data_dir / "train.jsonl"
    valid_file = data_dir / "valid.jsonl"
    assert train_file.exists() and valid_file.exists(), f"Missing train.jsonl or valid.jsonl in {data_dir}"

    # 2. Load clean BF16 base (explicitly NO 4-bit loading)
    print(f"Loading clean BF16 base: {args.base_model} (load_in_4bit=False)...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        args.base_model,
        load_in_4bit=False,
        dtype=torch.bfloat16,
        use_gradient_checkpointing="unsloth",
    )

    # 3. Attach LoRA to language layers ONLY (vision encoder frozen)
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        random_state=args.seed,
    )

    ds = load_dataset(
        "json",
        data_files={"train": str(train_file), "validation": str(valid_file)},
    )
    print(f"Loaded dataset: train={len(ds['train'])}, validation={len(ds['validation'])}", flush=True)

    def fmt_chat(example: dict) -> dict:
        text = tokenizer.apply_chat_template(
            example["messages"],
            tokenize=False,
            add_generation_prompt=False,
        )
        return {"text": text}

    ds = ds.map(fmt_chat)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = out_dir / "checkpoints"

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=SFTConfig(
            output_dir=str(ckpt_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.10,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=True,
            fp16=False,
            max_length=args.max_seq_len,
            dataset_text_field="text",
            seed=args.seed,
            data_seed=args.seed,
        ),
    )

    resume_arg = args.resume_from_checkpoint if args.resume_from_checkpoint else None
    train_result = trainer.train(resume_from_checkpoint=resume_arg)
    eval_metrics = trainer.evaluate()

    # 4. Save adapter, tokenizer, config, dataset manifest, and metrics (NO auto-merge or GGUF export)
    lora_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    manifest_src = data_dir / "manifest.json"
    if manifest_src.exists():
        shutil.copy2(manifest_src, out_dir / "dataset_manifest.json")

    metadata = {
        "base_model": args.base_model,
        "load_in_4bit": False,
        "precision": "bfloat16",
        "finetune_vision_layers": False,
        "lora_rank": args.rank,
        "lora_alpha": args.rank * 2,
        "epochs": args.epochs,
        "learning_rate": args.lr,
        "max_seq_len": args.max_seq_len,
        "seed": args.seed,
        "train_rows": len(ds["train"]),
        "valid_rows": len(ds["validation"]),
        "gpu": gpu_info,
        "auto_merge_or_gguf": False,
    }
    (out_dir / "training_config.json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    (out_dir / "training_metrics.json").write_text(
        json.dumps({"train": train_result.metrics, "eval": eval_metrics}, indent=2) + "\n",
        encoding="utf-8",
    )

    print(f"\nDONE: Saved clean BF16 LoRA adapter + metadata -> {out_dir}")
    print("NEXT: Evaluate this BF16 checkpoint on the 30-task frozen+blind suites BEFORE any DPO or GGUF export.")


if __name__ == "__main__":
    main()

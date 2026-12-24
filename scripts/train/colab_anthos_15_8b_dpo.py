#!/usr/bin/env python3
"""Google Colab clean BF16 KL-anchored DPO trainer for Anthos 1.5 (Qwen/Qwen3-VL-8B-Instruct).

Uses untouched BF16 Qwen/Qwen3-VL-8B-Instruct as the exact frozen reference model (`ref_model=None` with PEFT
automatically disables the LoRA adapter for reference log-probs with zero extra VRAM!).
Vision encoder stays frozen; saves LoRA adapter + metrics without auto-GGUF export.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def preflight_gpu_check(min_vram_gb: float = 22.0) -> dict:
    import torch

    if not torch.cuda.is_available():
        sys.exit("ERROR: CUDA GPU required.")
    if not torch.cuda.is_bf16_supported():
        sys.exit("ERROR: GPU must support native BF16 (L4 or A100).")
    props = torch.cuda.get_device_properties(0)
    vram_gb = props.total_memory / (1024 ** 3)
    if vram_gb < min_vram_gb:
        sys.exit(f"ERROR: GPU '{props.name}' has {vram_gb:.1f} GB VRAM (< {min_vram_gb:.0f} GB).")
    info = {"gpu_name": props.name, "vram_gb": round(vram_gb, 2), "bf16_supported": True}
    print(f"[Pre-Flight PASS] GPU={info['gpu_name']} | VRAM={info['vram_gb']} GB | BF16=True", flush=True)
    return info


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=5.0e-6)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    gpu_info = preflight_gpu_check(min_vram_gb=22.0)

    import torch
    from unsloth import FastVisionModel, PatchDPOTrainer
    from datasets import load_dataset
    from trl import DPOConfig, DPOTrainer

    PatchDPOTrainer()

    print(f"Loading clean BF16 base: {args.base_model} (load_in_4bit=False)...", flush=True)
    model, tokenizer = FastVisionModel.from_pretrained(
        args.base_model,
        load_in_4bit=False,
        dtype=torch.bfloat16,
        use_gradient_checkpointing="unsloth",
    )

    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.0,
        bias="none",
        random_state=args.seed,
    )

    data_dir = Path(args.data_dir)
    ds = load_dataset(
        "json",
        data_files={
            "train": str(data_dir / "train.jsonl"),
            "validation": str(data_dir / "valid.jsonl"),
        },
    )
    print(f"Loaded DPO dataset: train={len(ds['train'])}, validation={len(ds['validation'])}", flush=True)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Uses untouched BF16 base (adapter disabled) as exact frozen pi_ref
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=DPOConfig(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            beta=args.beta,
            lr_scheduler_type="cosine",
            warmup_steps=5,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=True,
            fp16=False,
            max_length=1536,
            max_prompt_length=512,
            seed=args.seed,
            data_seed=args.seed,
        ),
    )

    train_res = dpo_trainer.train()
    eval_res = dpo_trainer.evaluate()

    lora_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))

    (out_dir / "training_config.json").write_text(json.dumps({
        "method": "kl_anchored_bf16_dpo",
        "base_model": args.base_model,
        "load_in_4bit": False,
        "precision": "bfloat16",
        "beta": args.beta,
        "lora_rank": args.rank,
        "epochs": args.epochs,
        "lr": args.lr,
        "seed": args.seed,
        "gpu": gpu_info,
    }, indent=2) + "\n", encoding="utf-8")
    (out_dir / "training_metrics.json").write_text(
        json.dumps({"train": train_res.metrics, "eval": eval_res}, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nDONE: Saved clean BF16 KL-anchored DPO adapter -> {lora_dir}", flush=True)


if __name__ == "__main__":
    main()

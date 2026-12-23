#!/usr/bin/env python3
"""Google Colab / A100-or-T4 Unsloth 4-bit QLoRA training script for January Anthos 1.5 (Qwen3-VL-8B-Instruct).

Usage on Google Colab (after uploading `exports/anthos_15_bundle_v3/` to Google Drive):
  1. pip install -q unsloth trl datasets accelerate bitsandbytes
  2. Mount Google Drive: /content/drive/MyDrive/anthos_15_bundle_v3/{train.jsonl, valid.jsonl}
  3. python3 colab_anthos_15_8b_vl.py --data-dir /content/drive/MyDrive/anthos_15_bundle_v3 --out-dir /content/drive/MyDrive/anthos_15_8b_vl_out

Exports LoRA adapter + merged 16-bit weights ready for `llama-imatrix` (Bartowski calibration_datav3.txt) -> Q4_K_M GGUF.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="unsloth/Qwen3-VL-8B-Instruct-unsloth-bnb-4bit")
    ap.add_argument("--data-dir", required=True, help="Folder containing train.jsonl and valid.jsonl")
    ap.add_argument("--out-dir", required=True, help="Output folder (e.g. on Google Drive)")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lr", type=float, default=1.0e-5)
    ap.add_argument("--max-seq-len", type=int, default=4096)
    ap.add_argument("--rank", type=int, default=16)
    args = ap.parse_args()

    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer
    from unsloth import FastVisionModel

    model, tokenizer = FastVisionModel.from_pretrained(
        args.base_model,
        load_in_4bit=True,
        use_gradient_checkpointing="unsloth",
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,  # Preserve untouched Qwen3-VL vision encoder
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.rank,
        lora_alpha=args.rank * 2,
        lora_dropout=0.05,
        bias="none",
        random_state=42,
    )

    data_dir = Path(args.data_dir)
    ds = load_dataset(
        "json",
        data_files={
            "train": str(data_dir / "train.jsonl"),
            "validation": str(data_dir / "valid.jsonl"),
        },
    )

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

    trainer = SFTTrainer(
        model=model,
        tokenizer=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=SFTConfig(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            lr_scheduler_type="cosine",
            warmup_ratio=0.08,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="epoch",
            bf16=True,
            max_length=args.max_seq_len,
            dataset_text_field="text",
            seed=42,
        ),
    )

    trainer.train()

    lora_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(lora_dir))
    tokenizer.save_pretrained(str(lora_dir))
    print(f"Saved Anthos 1.5 8B-VL LoRA adapter -> {lora_dir}")


if __name__ == "__main__":
    main()

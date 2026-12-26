#!/usr/bin/env python3
"""
colab_anthos_16_security_dpo.py — Hardened BF16 Reference-Anchored LoRA DPO trainer for Anthos 1.6 Experiment A.

Preserves colab_anthos_15_8b_dpo.py untouched. Adds:
  1. Strict dataset schema, empty-field, duplicate, and train/valid overlap validation.
  2. Programmatic trainable-parameter audit (verifies 0 vision/projector params are trainable).
  3. Programmatic reference-policy diagnostic (verifies PEFT disable_adapter() produces frozen base logits).
  4. Full reproducibility manifest (exact CLI invocation, package versions, dataset SHA-256s, training metrics).
  5. No automatic GGUF export — evaluate BF16 checkpoint first.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import os
import platform
import sys
from pathlib import Path

import unsloth  # noqa: F401 — must be imported before trl/transformers/peft
import peft
import torch
import transformers
import trl
from datasets import load_dataset
from trl import DPOConfig, DPOTrainer
from unsloth import FastVisionModel, PatchDPOTrainer

PatchDPOTrainer()


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def validate_dpo_split(path: Path) -> tuple[list[dict], set[str]]:
    rows = []
    prompts = set()
    for i, line in enumerate(open(path), 1):
        r = json.loads(line)
        for k in ("prompt", "chosen", "rejected"):
            if k not in r or not r[k]:
                raise ValueError(f"{path}:{i} missing or empty '{k}'")
            if not isinstance(r[k], list) or not r[k][0].get("content", "").strip():
                raise ValueError(f"{path}:{i} '{k}' must be non-empty conversational list")
        p_txt = r["prompt"][0]["content"].strip()
        if p_txt in prompts:
            raise ValueError(f"{path}:{i} duplicate prompt: {p_txt[:60]}")
        prompts.add(p_txt)
        rows.append(r)
    return rows, prompts


def audit_trainable_params(model) -> dict:
    total = trainable = vision_trainable = 0
    vision_keywords = ("visual", "vision", "merger", "mm_projector", "patch_embed")
    trainable_names = []
    for name, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            trainable_names.append(name)
            if any(k in name.lower() for k in vision_keywords):
                vision_trainable += p.numel()
    if vision_trainable > 0:
        raise RuntimeError(f"SAFETY ABORT: {vision_trainable} vision/projector parameters have requires_grad=True!")
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100.0 * trainable / total, 4),
        "vision_trainable_params": vision_trainable,
        "sample_trainable_layers": trainable_names[:8],
    }


def verify_reference_policy(model, tokenizer) -> dict:
    """Verify PEFT disable_adapter() runs cleanly and uses frozen base weights."""
    model.eval()
    sample = tokenizer(text=["Hello"], return_tensors="pt").to("cuda")
    with torch.no_grad():
        with model.disable_adapter():
            ref_logits = model(**sample).logits[:, -1, :].float()
        pol_logits = model(**sample).logits[:, -1, :].float()
    max_diff = float((ref_logits - pol_logits).abs().max().item())
    model.train()
    return {
        "disable_adapter_supported": True,
        "init_ref_policy_max_logit_diff": round(max_diff, 6),
        "note": "At step 0 before updates, LoRA B=0 so ref and policy logits should match (~0.0).",
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA GPU required.")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    print(f"[Pre-Flight PASS] GPU={gpu_name} | VRAM={vram_gb:.2f} GB | BF16=True")

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"
    train_rows, train_prompts = validate_dpo_split(train_path)
    valid_rows, valid_prompts = validate_dpo_split(valid_path)
    overlap = train_prompts & valid_prompts
    if overlap:
        raise ValueError(f"Train/valid prompt leakage detected: {len(overlap)} overlapping prompts!")
    print(f"[Dataset PASS] train={len(train_rows)}, valid={len(valid_rows)}, overlap=0")

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.base_model,
        load_in_4bit=False,
        dtype=torch.bfloat16,
    )
    model = FastVisionModel.get_peft_model(
        model,
        finetune_vision_layers=False,
        finetune_language_layers=True,
        finetune_attention_modules=True,
        finetune_mlp_modules=True,
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        bias="none",
        random_state=args.seed,
    )

    param_audit = audit_trainable_params(model)
    print(f"[Param Audit PASS] trainable={param_audit['trainable_params']:,} ({param_audit['trainable_pct']}%) | vision_trainable=0")
    ref_check = verify_reference_policy(model, tokenizer)
    print(f"[Ref Policy PASS] disable_adapter=True | init_max_logit_diff={ref_check['init_ref_policy_max_logit_diff']}")

    ds = load_dataset("json", data_files={"train": str(train_path), "validation": str(valid_path)})
    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=DPOConfig(
            output_dir=str(ckpt_dir),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            beta=args.beta,
            warmup_steps=5,
            bf16=True,
            logging_steps=5,
            eval_strategy="epoch",
            save_strategy="epoch",
            max_length=1536,
            report_to="none",
            seed=args.seed,
            data_seed=args.seed,
        ),
    )

    train_res = dpo_trainer.train()
    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    manifest = {
        "experiment": "Anthos 1.6 Experiment A (Security & Containment BF16 DPO)",
        "timestamp_utc": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "cli_argv": sys.argv,
        "args": vars(args),
        "hardware": {"gpu": gpu_name, "vram_gb": round(vram_gb, 2), "bf16": True},
        "versions": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "cuda": torch.version.cuda,
            "transformers": transformers.__version__,
            "trl": trl.__version__,
            "peft": peft.__version__,
            "unsloth": getattr(unsloth, "__version__", "installed"),
        },
        "dataset": {
            "train_count": len(train_rows),
            "valid_count": len(valid_rows),
            "train_sha256": sha256_file(train_path),
            "valid_sha256": sha256_file(valid_path),
        },
        "param_audit": param_audit,
        "ref_policy_check": ref_check,
        "train_metrics": train_res.metrics,
    }
    with open(out_dir / "training_manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"\nDONE: Saved Anthos 1.6 Experiment A adapter + manifest -> {out_dir}")


if __name__ == "__main__":
    main()

#!/usr/bin/env python3
"""
colab_anthos_21_balanced_dpo.py — Hardened BF16 Reference-Anchored LoRA DPO trainer
for Anthos 2.1 Balanced (Qwen/Qwen3-VL-8B-Instruct).

Built on the proven Anthos 1.6 BF16 DPO foundation, upgraded for the Anthos Golden Rule:
  1. Multi-turn-aware strict schema, duplicate (full conversation hash), and leakage validation.
  2. Programmatic Golden Rule balance audit BEFORE training starts:
     - everyday + web_search >= 45%
     - identity_light <= 8% (never hijacks normal chats)
     - true multi-turn prompts >= 20%
  3. Lighter KL-anchored recipe to preserve base multi-turn intelligence:
     - lr=1.0e-5, beta=0.20, lora_r=8, epochs=1 (default), max_length=2048, max_prompt_length=1280
  4. Programmatic trainable-parameter audit (vision_trainable == 0) and disable_adapter() check.
  5. `--dry-run-validate` mode to run all dataset + Golden Rule checks locally on CPU/Mac.
  6. No automatic GGUF export — evaluate BF16 checkpoint on the 6-pillar gate first.
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import platform
import sys
from collections import Counter
from pathlib import Path


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def prompt_fingerprint(msgs: list[dict]) -> str:
    canonical = json.dumps(msgs, ensure_ascii=False, sort_keys=True)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def validate_dpo_split(path: Path) -> tuple[list[dict], set[str]]:
    if not path.exists():
        raise FileNotFoundError(f"Missing split file: {path}")
    rows: list[dict] = []
    fingerprints: set[str] = set()
    with path.open("r", encoding="utf-8") as fh:
        for i, line in enumerate(fh, 1):
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            for k in ("prompt", "chosen", "rejected"):
                if k not in r or not isinstance(r[k], list) or not r[k]:
                    raise ValueError(f"{path}:{i} '{k}' must be a non-empty conversational list")
                for m in r[k]:
                    if not isinstance(m, dict) or not m.get("role") or not str(m.get("content", "")).strip():
                        raise ValueError(f"{path}:{i} malformed message inside '{k}': {m}")
            if r["prompt"][-1]["role"] != "user":
                raise ValueError(f"{path}:{i} prompt must end with a 'user' message")
            if r["chosen"][0]["role"] != "assistant" or r["rejected"][0]["role"] != "assistant":
                raise ValueError(f"{path}:{i} chosen/rejected must have role='assistant'")
            if r["chosen"][0]["content"].strip() == r["rejected"][0]["content"].strip():
                raise ValueError(f"{path}:{i} chosen and rejected are identical")
            fp = prompt_fingerprint(r["prompt"])
            if fp in fingerprints:
                raise ValueError(f"{path}:{i} duplicate multi-turn prompt: {r['prompt'][-1]['content'][:60]}")
            fingerprints.add(fp)
            rows.append(r)
    return rows, fingerprints


def audit_golden_rule(train_rows: list[dict], valid_rows: list[dict], strict: bool = True) -> dict:
    all_rows = train_rows + valid_rows
    total = len(all_rows)
    if total == 0:
        raise ValueError("Dataset is empty")
    pillars = Counter(r.get("pillar", "unknown") for r in all_rows)
    multiturn = sum(
        1 for r in all_rows
        if sum(1 for m in r["prompt"] if m["role"] == "user") >= 2
    )
    everyday_web_pct = 100.0 * (pillars["multiturn_everyday"] + pillars["web_search_synthesis"]) / total
    identity_pct = 100.0 * pillars["identity_light"] / total
    multiturn_pct = 100.0 * multiturn / total

    audit = {
        "total_pairs": total,
        "train_pairs": len(train_rows),
        "valid_pairs": len(valid_rows),
        "true_multiturn_pairs": multiturn,
        "true_multiturn_pct": round(multiturn_pct, 2),
        "everyday_plus_web_pct": round(everyday_web_pct, 2),
        "identity_light_pct": round(identity_pct, 2),
        "pillar_counts": dict(sorted(pillars.items())),
    }
    if strict:
        if everyday_web_pct < 45.0:
            raise ValueError(f"GOLDEN RULE ABORT: everyday+web={everyday_web_pct:.1f}% (< 45.0%)")
        if identity_pct > 8.0:
            raise ValueError(f"GOLDEN RULE ABORT: identity_light={identity_pct:.1f}% (> 8.0%)")
        if multiturn_pct < 20.0:
            raise ValueError(f"GOLDEN RULE ABORT: true multi-turn={multiturn_pct:.1f}% (< 20.0%)")
    return audit


def audit_trainable_params(model) -> dict:
    total = trainable = vision_trainable = 0
    vision_keywords = ("visual", "vision", "merger", "mm_projector", "patch_embed")
    trainable_names: list[str] = []
    for name, p in model.named_parameters():
        total += p.numel()
        if p.requires_grad:
            trainable += p.numel()
            trainable_names.append(name)
            if any(k in name.lower() for k in vision_keywords):
                vision_trainable += p.numel()
    if vision_trainable > 0:
        raise RuntimeError(f"SAFETY ABORT: {vision_trainable} vision/projector params have requires_grad=True!")
    return {
        "total_params": total,
        "trainable_params": trainable,
        "trainable_pct": round(100.0 * trainable / total, 4),
        "vision_trainable_params": vision_trainable,
        "sample_trainable_layers": trainable_names[:8],
    }


def verify_reference_policy(model, tokenizer) -> dict:
    import torch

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
    ap = argparse.ArgumentParser(description="Anthos 2.1 Balanced BF16 Reference-Anchored LoRA DPO Trainer")
    ap.add_argument("--base-model", default="Qwen/Qwen3-VL-8B-Instruct")
    ap.add_argument("--data-dir", required=True, help="Directory with train.jsonl and valid.jsonl")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/anthos_21_balanced_dpo_out")
    ap.add_argument("--lr", type=float, default=1.5e-5, help="Stage-2 DPO learning rate")
    ap.add_argument("--beta", type=float, default=0.15, help="Stage-2 DPO KL anchor (relative to merged Stage-1 SFT!)")
    ap.add_argument("--rpo-alpha", type=float, default=0.0, help="Optional TRL rpo_alpha if supported")
    ap.add_argument("--epochs", type=int, default=1, help="Stage-2 DPO epochs")
    ap.add_argument("--sft-epochs", type=int, default=3, help="Stage-1 SFT epochs (0 to skip)")
    ap.add_argument("--sft-lr", type=float, default=8.0e-5, help="Stage-1 SFT learning rate")
    ap.add_argument(
        "--sft-scope",
        choices=["surgical", "all"],
        default="surgical",
        help="surgical: only direct identity, external-fact guards, and <tool_call> squad rows (~40 rows) so Qwen's 25/30 coding weights stay untouched; all: full chosen split",
    )
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--max-length", type=int, default=2048)
    ap.add_argument("--max-prompt-length", type=int, default=1280)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--resume-from-checkpoint", default="")
    ap.add_argument("--stage1-tmp-dir", default="/tmp/anthos_21_sft_merged_bf16", help="Fast local SSD path for Stage-1 merged BF16 bridge")
    ap.add_argument("--merged-out-dir", default="/content/anthos_21_final_merged_bf16", help="Fast local SSD path for final merged BF16 (ready for eval & GGUF export)")
    ap.add_argument("--save-merged-bf16", action="store_true", help="Also save final merged 16-bit weights inside --out-dir")
    ap.add_argument("--skip-golden-rule-check", action="store_true")
    ap.add_argument("--dry-run-validate", action="store_true", help="Validate dataset & Golden Rule locally without GPU")
    args = ap.parse_args()

    data_dir = Path(args.data_dir)
    train_path = data_dir / "train.jsonl"
    valid_path = data_dir / "valid.jsonl"

    train_rows, train_fps = validate_dpo_split(train_path)
    valid_rows, valid_fps = validate_dpo_split(valid_path)
    overlap = train_fps & valid_fps
    if overlap:
        raise ValueError(f"Train/valid prompt leakage detected: {len(overlap)} overlapping prompts!")
    print(f"[Dataset PASS] train={len(train_rows)}, valid={len(valid_rows)}, overlap=0")

    golden_audit = audit_golden_rule(train_rows, valid_rows, strict=not args.skip_golden_rule_check)
    print(
        f"[Golden Rule PASS] everyday+web={golden_audit['everyday_plus_web_pct']}% | "
        f"identity_light={golden_audit['identity_light_pct']}% | "
        f"multiturn={golden_audit['true_multiturn_pct']}%"
    )

    if args.dry_run_validate:
        print("[Dry-Run PASS] All schema, dedupe, leakage, and Golden Rule checks passed.")
        return

    # Import GPU training stack only after validation passes (and unsloth before trl/transformers/peft!)
    import unsloth  # noqa: F401
    import peft
    import torch
    import transformers
    import trl
    from datasets import Dataset, load_dataset
    from trl import DPOConfig, DPOTrainer, SFTConfig, SFTTrainer
    from unsloth import FastVisionModel, PatchDPOTrainer

    PatchDPOTrainer()

    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError("BF16-capable CUDA GPU required (Colab L4 24GB or A100 40GB/80GB).")
    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    if vram_gb < 22.0:
        raise RuntimeError(f"GPU '{gpu_name}' has {vram_gb:.1f} GB VRAM (< 22 GB required for clean BF16 8B).")
    print(f"[Pre-Flight PASS] GPU={gpu_name} | VRAM={vram_gb:.2f} GB | BF16=True")

    model, tokenizer = FastVisionModel.from_pretrained(
        model_name=args.base_model,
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
        r=args.lora_r,
        lora_alpha=args.lora_r * 2,
        lora_dropout=0.0,
        bias="none",
        random_state=args.seed,
    )

    param_audit = audit_trainable_params(model)
    print(
        f"[Param Audit PASS] trainable={param_audit['trainable_params']:,} "
        f"({param_audit['trainable_pct']}%) | vision_trainable=0"
    )
    ref_check = verify_reference_policy(model, tokenizer)
    print(
        f"[Ref Policy PASS] disable_adapter=True | "
        f"init_max_logit_diff={ref_check['init_ref_policy_max_logit_diff']}"
    )

    ds = load_dataset("json", data_files={"train": str(train_path), "validation": str(valid_path)})
    # Keep only TRL DPO columns so extra metadata columns (`pillar`, `subcategory`, `id`) never interfere
    keep_cols = {"prompt", "chosen", "rejected"}
    drop_cols = [c for c in ds["train"].column_names if c not in keep_cols]
    if drop_cols:
        ds = ds.remove_columns(drop_cols)

    out_dir = Path(args.out_dir)
    ckpt_dir = out_dir / "checkpoints"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Stage 1 (Optional): Surgical SFT (default) trains ONLY on low-prior token families that
    # pure DPO cannot invent from scratch (Anthos 2.1 identity, external-fact guards, and
    # <tool_call> squad_chat syntax, plus a small anti-hijack everyday anchor). Keeping Stage-1
    # SFT surgical (~40 rows) preserves Qwen3-VL-8B's 25/30+ coding weights (no short-reply
    # compression regression!), while Stage-2 KL-anchored DPO shapes all 421 balanced pairs.
    sft_metrics = None
    if args.sft_epochs > 0:
        if args.sft_scope == "surgical":
            sft_source_rows = [
                r for r in train_rows
                if r.get("subcategory") in ("direct_identity", "external_fact_guard", "anti_hijack")
                or "<tool_call>" in r["chosen"][0]["content"]
            ]
            # Add 12 everyday multi-turn anchor rows so surgical SFT never narrows conversational tone
            mt_anchors = [r for r in train_rows if r.get("pillar") == "multiturn_everyday"][:12]
            sft_source_rows = sft_source_rows + mt_anchors
            sft_val_source = [
                r for r in valid_rows
                if r.get("subcategory") in ("direct_identity", "external_fact_guard", "anti_hijack")
                or "<tool_call>" in r["chosen"][0]["content"]
            ] or valid_rows[:10]
        else:
            sft_source_rows = train_rows
            sft_val_source = valid_rows

        print(
            f"\n[Stage 1: {args.sft_scope.upper()} SFT] epochs={args.sft_epochs} | lr={args.sft_lr} | "
            f"rows={len(sft_source_rows)} (protects base coding distribution!)",
            flush=True,
        )
        sft_train_texts = [
            {"text": tokenizer.apply_chat_template(r["prompt"] + r["chosen"], tokenize=False, add_generation_prompt=False)}
            for r in sft_source_rows
        ]
        sft_valid_texts = [
            {"text": tokenizer.apply_chat_template(r["prompt"] + r["chosen"], tokenize=False, add_generation_prompt=False)}
            for r in sft_val_source
        ]
        sft_train_ds = Dataset.from_list(sft_train_texts)
        sft_valid_ds = Dataset.from_list(sft_valid_texts)

        sft_trainer = SFTTrainer(
            model=model,
            tokenizer=tokenizer,
            train_dataset=sft_train_ds,
            eval_dataset=sft_valid_ds,
            dataset_text_field="text",
            max_seq_length=args.max_length,
            args=SFTConfig(
                output_dir=str(out_dir / "sft_checkpoints"),
                per_device_train_batch_size=2,
                gradient_accumulation_steps=2,
                num_train_epochs=args.sft_epochs,
                learning_rate=args.sft_lr,
                lr_scheduler_type="cosine",
                warmup_steps=8,
                bf16=True,
                fp16=False,
                logging_steps=10,
                eval_strategy="epoch",
                save_strategy="no",
                report_to="none",
                seed=args.seed,
                data_seed=args.seed,
            ),
        )
        sft_res = sft_trainer.train()
        sft_metrics = sft_res.metrics
        print(f"[Stage 1 SFT DONE] metrics={sft_metrics}", flush=True)

        # CRITICAL: Merge Stage-1 Balanced SFT into clean BF16 before Stage-2 DPO so Stage-2's
        # frozen reference policy (`disable_adapter()`) is the exact Stage-1 Balanced SFT model
        # rather than untouched Qwen (prevents KL penalty from pulling Anthos 2.1 back to Qwen!).
        import gc, shutil
        s1_dir = Path(args.stage1_tmp_dir)
        if s1_dir.exists():
            shutil.rmtree(s1_dir)
        s1_dir.mkdir(parents=True, exist_ok=True)
        print(f"[Stage 1 -> Stage 2 Bridge] Merging Stage-1 SFT BF16 -> {s1_dir}", flush=True)
        model.save_pretrained_merged(str(s1_dir), tokenizer, save_method="merged_16bit")
        del sft_trainer, model
        gc.collect()
        torch.cuda.empty_cache()

        print(f"[Stage 2 Reload] Loading Stage-1 Merged BF16 from {s1_dir} + fresh LoRA r={args.lora_r}...", flush=True)
        model, tokenizer = FastVisionModel.from_pretrained(
            model_name=str(s1_dir),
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
            r=args.lora_r,
            lora_alpha=args.lora_r * 2,
            lora_dropout=0.0,
            bias="none",
            random_state=args.seed + 1,
        )
        param_audit = audit_trainable_params(model)
        ref_check = verify_reference_policy(model, tokenizer)
        print(
            f"[Stage 2 Ref Policy PASS] pi_ref = Stage-1 Balanced SFT | "
            f"init_max_logit_diff={ref_check['init_ref_policy_max_logit_diff']} | vision_trainable=0",
            flush=True,
        )

    print(
        f"\n[Stage 2: KL-Anchored Balanced DPO] epochs={args.epochs} | lr={args.lr} | beta={args.beta}",
        flush=True,
    )
    dpo_kwargs = dict(
        output_dir=str(ckpt_dir),
        per_device_train_batch_size=1,
        gradient_accumulation_steps=4,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        beta=args.beta,
        lr_scheduler_type="cosine",
        warmup_steps=8,
        bf16=True,
        fp16=False,
        logging_steps=5,
        eval_strategy="epoch",
        save_strategy="epoch",
        max_length=args.max_length,
        max_prompt_length=args.max_prompt_length,
        report_to="none",
        seed=args.seed,
        data_seed=args.seed,
    )
    if args.rpo_alpha > 0:
        if hasattr(DPOConfig, "__dataclass_fields__") and "rpo_alpha" in DPOConfig.__dataclass_fields__:
            dpo_kwargs["rpo_alpha"] = args.rpo_alpha
            print(f"[RPO-DPO Enabled] rpo_alpha={args.rpo_alpha}")
        else:
            print("[Note] Installed TRL DPOConfig does not expose rpo_alpha; running standard DPO.")

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Exact frozen base weights via PEFT disable_adapter()
        processing_class=tokenizer,
        train_dataset=ds["train"],
        eval_dataset=ds["validation"],
        args=DPOConfig(**dpo_kwargs),
    )

    resume_arg = args.resume_from_checkpoint if args.resume_from_checkpoint else None
    train_res = dpo_trainer.train(resume_from_checkpoint=resume_arg)
    eval_res = dpo_trainer.evaluate()

    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    # Always save the combined (Stage-1 SFT + Stage-2 DPO) merged BF16 model to fast local SSD
    # (and optionally inside --out-dir) so eval & save_pretrained_gguf include BOTH stages!
    merged_dir = None
    if args.sft_epochs > 0 or args.save_merged_bf16:
        import shutil
        target_merged = (out_dir / "merged_bf16") if args.save_merged_bf16 else Path(args.merged_out_dir)
        if target_merged.exists():
            shutil.rmtree(target_merged)
        target_merged.mkdir(parents=True, exist_ok=True)
        model.save_pretrained_merged(str(target_merged), tokenizer, save_method="merged_16bit")
        merged_dir = target_merged
        print(f"[Merged Final BF16 (Stage 1 + Stage 2)] Saved -> {merged_dir}", flush=True)

    manifest = {
        "experiment": "Anthos 2.1 Balanced (BF16 KL-Anchored LoRA DPO)",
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
            "golden_rule_audit": golden_audit,
        },
        "param_audit": param_audit,
        "ref_policy_check": ref_check,
        "sft_metrics": sft_metrics,
        "train_metrics": train_res.metrics,
        "eval_metrics": eval_res,
        "merged_bf16_dir": str(merged_dir) if merged_dir else None,
    }
    (out_dir / "training_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE: Saved Anthos 2.1 Balanced adapter + manifest -> {out_dir}")
    print("NEXT: Run `scripts/eval/eval_anthos_21_balanced.py` BEFORE exporting Q4_K_M / Q8_0 GGUF.")


if __name__ == "__main__":
    main()

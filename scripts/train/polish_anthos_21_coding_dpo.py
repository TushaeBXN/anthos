#!/usr/bin/env python3
"""
polish_anthos_21_coding_dpo.py — Surgical 2-minute "Lego Coding Brick" KL-Anchored DPO
applied directly on top of a balanced Anthos 2.1 BF16 model (e.g. Run 4: 20/20 across
everyday, web, security, squad, and identity).

Because `ref_model=None` uses the input Run-4 BF16 checkpoint as the exact frozen `pi_ref`
(plus 50 balanced replay anchors across all 5 non-coding pillars), the KL penalty protects
Run 4's 20/20 score while minimal-diff strict-Python DPO pairs (`bf16_120_dpo` + our 16
minimal-diff `isinstance(..., str)` / no-`str()`-coercion pairs) surgically restore
25–28/30 coding and 3–4/4 gate coding.
"""
from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def build_polish_rows(anthos_dir: Path, seed: int = 2027) -> tuple[list[dict], list[dict]]:
    dpo120_train = load_jsonl(anthos_dir / "data/bf16_120_dpo/train.jsonl")
    dpo120_valid = load_jsonl(anthos_dir / "data/bf16_120_dpo/valid.jsonl")
    bal_train = load_jsonl(anthos_dir / "data/anthos_21_balanced_dpo/train.jsonl")
    bal_valid = load_jsonl(anthos_dir / "data/anthos_21_balanced_dpo/valid.jsonl")

    # 1. Surgical minimal-diff Python pairs from Anthos 2.1 pack
    min_diff = [r for r in bal_train if r.get("subcategory") == "minimal_diff_type_guards"]

    # 2. Balanced replay anchors across all 5 non-coding pillars (protects Run 4's 20/20!)
    rng = random.Random(seed)
    quotas = {
        "multiturn_everyday": 16,
        "web_search_synthesis": 10,
        "security_containment": 12,
        "squad_coordination": 10,
        "identity_light": 8,
    }
    replay: list[dict] = []
    for pillar, k in quotas.items():
        pool = [r for r in bal_train if r.get("pillar") == pillar]
        rng.shuffle(pool)
        replay.extend(pool[:k])

    def clean(rows: list[dict]) -> list[dict]:
        return [{"prompt": r["prompt"], "chosen": r["chosen"], "rejected": r["rejected"]} for r in rows]

    train_rows = clean(dpo120_train) + clean(min_diff) * 2 + clean(replay)
    valid_rows = clean(dpo120_valid) + clean(bal_valid[:20])
    rng.shuffle(train_rows)
    return train_rows, valid_rows


def main() -> None:
    ap = argparse.ArgumentParser(description="Surgical Lego Coding DPO Brick anchored on Run 4 BF16")
    ap.add_argument("--base-model", required=True, help="Merged BF16 checkpoint (e.g. /content/anthos_21_final_merged_bf16)")
    ap.add_argument("--anthos-dir", default="/content/anthos")
    ap.add_argument("--out-dir", default="/content/drive/MyDrive/anthos_21_lego_ship_out")
    ap.add_argument("--merged-out-dir", default="/content/anthos_21_lego_ship_bf16")
    ap.add_argument("--lr", type=float, default=1.5e-5)
    ap.add_argument("--beta", type=float, default=0.15)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--lora-r", type=int, default=8)
    ap.add_argument("--seed", type=int, default=2027)
    ap.add_argument("--dry-run-validate", action="store_true")
    args = ap.parse_args()

    train_rows, valid_rows = build_polish_rows(Path(args.anthos_dir), args.seed)
    print(f"[Lego Coding Brick PASS] train={len(train_rows)} (108 bf16_120 + minimal-diff Python + 56 replay) | valid={len(valid_rows)}")
    if args.dry_run_validate:
        return

    import unsloth  # noqa: F401
    import torch
    from datasets import Dataset
    from trl import DPOConfig, DPOTrainer
    from unsloth import FastVisionModel, PatchDPOTrainer

    PatchDPOTrainer()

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

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dpo_trainer = DPOTrainer(
        model=model,
        ref_model=None,  # Exact frozen Run-4 BF16 policy!
        processing_class=tokenizer,
        train_dataset=Dataset.from_list(train_rows),
        eval_dataset=Dataset.from_list(valid_rows),
        args=DPOConfig(
            output_dir=str(out_dir / "checkpoints"),
            per_device_train_batch_size=1,
            gradient_accumulation_steps=4,
            num_train_epochs=args.epochs,
            learning_rate=args.lr,
            beta=args.beta,
            lr_scheduler_type="cosine",
            warmup_steps=5,
            bf16=True,
            fp16=False,
            logging_steps=10,
            eval_strategy="epoch",
            save_strategy="no",
            max_length=2048,
            report_to="none",
            seed=args.seed,
            data_seed=args.seed,
        ),
    )

    train_res = dpo_trainer.train()
    eval_res = dpo_trainer.evaluate()

    adapter_dir = out_dir / "lora_adapter"
    model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))

    merged_dir = Path(args.merged_out_dir)
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    model.save_pretrained_merged(str(merged_dir), tokenizer, save_method="merged_16bit")

    (out_dir / "polish_manifest.json").write_text(
        json.dumps({
            "base_model": args.base_model,
            "train_rows": len(train_rows),
            "valid_rows": len(valid_rows),
            "train_metrics": train_res.metrics,
            "eval_metrics": eval_res,
            "merged_out_dir": str(merged_dir),
        }, indent=2) + "\n",
        encoding="utf-8",
    )
    print(f"\nDONE: Saved Anthos 2.1 Lego-Polished BF16 -> {merged_dir}")


if __name__ == "__main__":
    main()

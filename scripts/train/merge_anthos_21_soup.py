#!/usr/bin/env python3
"""
merge_anthos_21_soup.py — Clean BF16 Weight-Space ("Lego") Merger for two fine-tuned checkpoints
sharing the exact same base architecture (Qwen/Qwen3-VL-8B-Instruct).

Computes per-tensor BF16 linear interpolation:
    W_out = alpha * W_a + (1 - alpha) * W_b

Vision / projector / merger weights are copied bit-for-bit untouched from Model A (which equals Base),
while language weights blend Model A (e.g. Run 4: 20/20 on everyday, web, security, squad, identity)
with Model B (e.g. Run 5: 25/30 coding + minimal-diff Python guards).

Streams one safetensors shard at a time on CPU (~6 GB RAM peak, ~30 seconds total).
"""
from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file


VISION_KEYWORDS = ("visual", "vision", "merger", "mm_projector", "patch_embed")


def is_vision_key(key: str) -> bool:
    low = key.lower()
    return any(k in low for k in VISION_KEYWORDS)


def main() -> None:
    ap = argparse.ArgumentParser(description="BF16 Lego Weight-Space Merger for Anthos 2.1")
    ap.add_argument("--model-a", required=True, help="Primary merged BF16 dir (e.g. Run 4: 20/20 across 5 pillars)")
    ap.add_argument("--model-b", required=True, help="Secondary merged BF16 dir (e.g. Run 5: 25/30 coding)")
    ap.add_argument("--alpha", type=float, default=0.60, help="Weight for Model A (Model B gets 1 - alpha)")
    ap.add_argument("--out-dir", required=True, help="Output directory for merged BF16 model")
    args = ap.parse_args()

    if not (0.0 <= args.alpha <= 1.0):
        raise ValueError(f"--alpha must be in [0.0, 1.0], got {args.alpha}")

    dir_a = Path(args.model_a)
    dir_b = Path(args.model_b)
    out_dir = Path(args.out_dir)
    if not dir_a.exists() or not dir_b.exists():
        raise FileNotFoundError(f"Missing model dir(s): A={dir_a.exists()}, B={dir_b.exists()}")

    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # Copy tokenizer, configs, and index JSON from Model A
    shards_a = sorted(dir_a.glob("*.safetensors"))
    shards_b = {p.name: p for p in dir_b.glob("*.safetensors")}
    if not shards_a:
        raise RuntimeError(f"No .safetensors shards found in {dir_a}")

    for item in dir_a.iterdir():
        if item.is_file() and item.suffix != ".safetensors":
            shutil.copy2(item, out_dir / item.name)

    blended_count = 0
    vision_kept = 0
    alpha = args.alpha
    beta = 1.0 - alpha

    print(f"[Lego BF16 Merge] {alpha:.2f} * {dir_a.name} + {beta:.2f} * {dir_b.name} -> {out_dir}", flush=True)
    for shard_a in shards_a:
        if shard_a.name not in shards_b:
            raise RuntimeError(f"Shard mismatch: {shard_a.name} missing in {dir_b}")
        sd_a = load_file(str(shard_a), device="cpu")
        sd_b = load_file(str(shards_b[shard_a.name]), device="cpu")
        out_sd = {}
        for k, ta in sd_a.items():
            if k not in sd_b or is_vision_key(k) or not ta.is_floating_point():
                out_sd[k] = ta
                if is_vision_key(k):
                    vision_kept += 1
            else:
                tb = sd_b[k]
                merged = (alpha * ta.float() + beta * tb.float()).to(ta.dtype)
                out_sd[k] = merged
                blended_count += 1
        save_file(out_sd, str(out_dir / shard_a.name))
        print(f"  Merged shard {shard_a.name} ({len(out_sd)} tensors)", flush=True)

    manifest = {
        "method": "bf16_lego_soup_merge",
        "model_a": str(dir_a),
        "model_b": str(dir_b),
        "alpha": alpha,
        "beta": beta,
        "blended_language_tensors": blended_count,
        "untouched_vision_tensors": vision_kept,
    }
    (out_dir / "merge_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nDONE: Blended {blended_count} language tensors ({vision_kept} vision tensors untouched) -> {out_dir}")


if __name__ == "__main__":
    main()

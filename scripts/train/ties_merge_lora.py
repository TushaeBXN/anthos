#!/usr/bin/env python3
"""
ties_merge_lora.py — Exact Dense Weight-Space TIES-Merging for MLX LoRA Adapters.

Unlike naive LoRA matrix averaging (0.5*B1+0.5*B2)@(0.5*A1+0.5*A2), which introduces
corrupted bilinear cross-terms (B1@A2 + B2@A1) across unaligned rank-r subspaces,
this script computes the EXACT dense update per adapted linear layer:

    delta_i = (scale_i * lora_b_i.T) @ lora_a_i.T     (in float32)

and merges multiple adapters via TIES-Merging (Yadav et al., NeurIPS 2023):
  1. TRIM: zero out bottom `trim_pct` smallest-magnitude noisy parameters per tensor.
  2. ELECT SIGN: resolve sign conflicts across adapters via weighted magnitude sum.
  3. DISJOINT MERGE: average ONLY updates agreeing with the elected sign (zero
     destructive cancellation between an active update and a trimmed/conflicting one).

Usage:
  python3 scripts/train/ties_merge_lora.py \
    --model mlx-community/Qwen3-4B-4bit \
    --adapter1 adapters/anthos_v31 --w1 0.55 \
    --adapter2 adapters/anthos_v32 --w2 0.45 \
    --trim-pct 0.20 --save-path export/tmp_ties_hf
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
import numpy as np
from mlx_lm.utils import dequantize_model, load, save


def load_adapter(adapter_dir: Path, weights_file: str = "adapters.safetensors") -> tuple[dict[str, mx.array], float]:
    cfg_path = adapter_dir / "adapter_config.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    scale = float(cfg.get("lora_parameters", {}).get("scale", 32.0))
    weights = mx.load(str(adapter_dir / weights_file))
    return weights, scale


def ties_merge_two(d1: mx.array, d2: mx.array, w1: float, w2: float, trim_pct: float) -> tuple[mx.array, float, float]:
    """Exact TIES-Merge of two float32 dense delta tensors."""
    if trim_pct > 0.0:
        a1 = np.abs(np.array(d1, copy=False))
        a2 = np.abs(np.array(d2, copy=False))
        th1 = float(np.quantile(a1, trim_pct))
        th2 = float(np.quantile(a2, trim_pct))
        t1 = mx.where(mx.abs(d1) >= th1, d1, 0.0)
        t2 = mx.where(mx.abs(d2) >= th2, d2, 0.0)
    else:
        t1, t2 = d1, d2

    elected = mx.sign(w1 * t1 + w2 * t2)
    m1 = (mx.sign(t1) == elected) & (t1 != 0.0)
    m2 = (mx.sign(t2) == elected) & (t2 != 0.0)

    # Stats: fraction of non-zero elements where both adapters had opposite signs
    conflict_rate = float(mx.mean((mx.sign(t1) * mx.sign(t2)) < 0).item())
    agree_rate = float(mx.mean((mx.sign(t1) * mx.sign(t2)) > 0).item())

    num = (w1 * t1) * m1 + (w2 * t2) * m2
    den = w1 * m1.astype(mx.float32) + w2 * m2.astype(mx.float32)
    merged = mx.where(den > 0.0, num / mx.maximum(den, 1e-8), 0.0)
    return merged, agree_rate, conflict_rate


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="mlx-community/Qwen3-4B-4bit")
    ap.add_argument("--adapter1", required=True)
    ap.add_argument("--file1", default="adapters.safetensors")
    ap.add_argument("--w1", type=float, default=0.55)
    ap.add_argument("--adapter2", required=True)
    ap.add_argument("--file2", default="adapters.safetensors")
    ap.add_argument("--w2", type=float, default=0.45)
    ap.add_argument("--trim-pct", type=float, default=0.20)
    ap.add_argument("--lambda-scale", type=float, default=1.0, help="Global multiplier on merged delta")
    ap.add_argument("--save-path", required=True)
    args = ap.parse_args()

    print(f"Loading base model: {args.model}", flush=True)
    model, tokenizer, config = load(args.model, return_config=True)
    print("Dequantizing base model...", flush=True)
    model = dequantize_model(model)
    config.pop("quantization", None)
    config.pop("quantization_config", None)

    w1_dict, s1 = load_adapter(Path(args.adapter1), args.file1)
    w2_dict, s2 = load_adapter(Path(args.adapter2), args.file2)
    print(f"Adapter 1: {args.adapter1}/{args.file1} (scale={s1}, weight={args.w1})", flush=True)
    print(f"Adapter 2: {args.adapter2}/{args.file2} (scale={s2}, weight={args.w2})", flush=True)
    print(f"TIES params: trim_pct={args.trim_pct}, lambda_scale={args.lambda_scale}", flush=True)

    merged_layers = 0
    agrees, conflicts = [], []
    for name, mod in model.named_modules():
        ka = f"{name}.lora_a"
        kb = f"{name}.lora_b"
        if ka in w1_dict and kb in w1_dict and ka in w2_dict and kb in w2_dict:
            a1 = w1_dict[ka].astype(mx.float32)
            b1 = w1_dict[kb].astype(mx.float32)
            a2 = w2_dict[ka].astype(mx.float32)
            b2 = w2_dict[kb].astype(mx.float32)

            # Exact MLX LoRALinear.fuse formula: delta = (scale * lora_b.T) @ lora_a.T
            d1 = (s1 * b1.T) @ a1.T
            d2 = (s2 * b2.T) @ a2.T
            delta, ag, cf = ties_merge_two(d1, d2, args.w1, args.w2, args.trim_pct)
            if args.lambda_scale != 1.0:
                delta = delta * args.lambda_scale

            mod.weight = mod.weight + delta.astype(mod.weight.dtype)
            mx.eval(mod.weight)
            agrees.append(ag)
            conflicts.append(cf)
            merged_layers += 1

    print(
        f"TIES-merged {merged_layers} linear layers | "
        f"mean sign-agreement={np.mean(agrees)*100:.1f}%, mean sign-conflict resolved={np.mean(conflicts)*100:.1f}%",
        flush=True,
    )

    save_path = Path(args.save_path)
    save(save_path, args.model, model, tokenizer, config, donate_model=False)
    print(f"Saved TIES-merged HF model -> {save_path}", flush=True)


if __name__ == "__main__":
    main()

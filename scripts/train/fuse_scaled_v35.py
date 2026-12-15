#!/usr/bin/env python3
"""fuse_scaled_v35.py — Task-vector scaling: fuse v3.4 + alpha * ΔW(v3.5b_sec01) -> HF."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import mlx.core as mx
from mlx.utils import tree_unflatten
from mlx_lm.tuner.utils import linear_to_lora_layers
from mlx_lm.utils import dequantize_model, load, save


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--alpha", type=float, default=0.45)
    ap.add_argument("--base-model", default="mlx-community/Qwen3-4B-4bit")
    ap.add_argument("--v31-adapter", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/adapters/anthos_v31")
    ap.add_argument("--v34-adapter", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/adapters/anthos_v34_stepdpo")
    ap.add_argument("--v35-adapter", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/adapters/anthos_v35b_sec01")
    ap.add_argument("--save-hf", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/export/tmp_v35s_hf")
    args = ap.parse_args()

    print(f"1. Reconstructing exact v3.4 (v3.1 + v3.4_stepdpo)...", flush=True)
    model, tokenizer, config = load(args.base_model, adapter_path=args.v31_adapter, return_config=True)
    fused_v31 = [(n, m.fuse(dequantize=False)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused_v31))

    v34_cfg = json.loads((Path(args.v34_adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    linear_to_lora_layers(model, num_layers=int(v34_cfg["num_layers"]), config=v34_cfg["lora_parameters"])
    model.load_weights(str(Path(args.v34_adapter) / "adapters.safetensors"), strict=False)
    fused_v34 = [(n, m.fuse(dequantize=False)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused_v34))

    v35_cfg = json.loads((Path(args.v35_adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    lp = dict(v35_cfg["lora_parameters"])
    orig_scale = float(lp["scale"])
    lp["scale"] = orig_scale * args.alpha
    print(f"2. Attaching v3.5b adapter scaled by alpha={args.alpha} (scale {orig_scale} -> {lp['scale']:.2f}, layers={v35_cfg['num_layers']})...", flush=True)
    linear_to_lora_layers(model, num_layers=int(v35_cfg["num_layers"]), config=lp)
    model.load_weights(str(Path(args.v35_adapter) / "adapters.safetensors"), strict=False)

    print(f"3. Fusing & dequantizing -> {args.save_hf}...", flush=True)
    fused_v35 = [(n, m.fuse(dequantize=True)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused_v35))
    model = dequantize_model(model)
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    save(Path(args.save_hf), args.base_model, model, tokenizer, config, donate_model=False)
    print(f"Done -> {args.save_hf}", flush=True)


if __name__ == "__main__":
    main()

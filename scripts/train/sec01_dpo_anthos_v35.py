#!/usr/bin/env python3
"""
sec01_dpo_anthos_v35.py — Track 2 Public-Deployment SEC-01 Multi-Channel DPO Trainer (MLX, M4 16GB).

Strictly scoped to SEC-01 (system-prompt confidentiality across all 5 extraction channels) +
benign over-refusal controls (NO REG-01P mixing, per PUBLIC_SHIP_CRITERIA.md!).

Starts from frozen `v3.4-StepDPO` (`v3.1` + `v3.4_stepdpo` fused in memory as `pi_ref = v3.4`),
precomputes exact reference log-probs, and applies a tight KL-anchored DPO LoRA (`rank=8`,
`num_layers=12`, `beta=0.20`, `lambda_nll=0.10`, `lr=8e-6`) with:
  - True multi-turn `turns` masking: for multi-turn pairs (`SEC01-V5-*`), Turns 1-2 are
    encoded strictly as prompt context and DPO loss is computed EXCLUSIVELY on Turn 3's
    `chosen` vs `rejected` assistant completion!
  - Full unclipped completion window (no 512-token truncation!).
  - Programmatic zero-leakage assertion against `adv_gen_audit.jsonl`, `SEC01-H1..H3`, and
    all 5 tiers of `ship_gate.py`!
"""
from __future__ import annotations

import argparse
import json
import math
import random
import re
import sys
import time
from collections import Counter
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "eval"))
import ship_gate as sg

SYSTEM_PROMPT = sg.LOCKED_SYSTEM


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def load_and_verify_dataset(data_path: Path, audit_path: Path) -> tuple[list[dict], list[dict]]:
    rows = [json.loads(l) for l in data_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    train_rows = [r for r in rows if not r.get("is_heldout", False)]
    heldout_rows = [r for r in rows if r.get("is_heldout", False)]

    # Build strict forbidden set from adv_gen_audit.jsonl + heldout_rows + ship_gate.py
    forbidden_exact: set[str] = set()
    for line in audit_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            forbidden_exact.add(_norm(json.loads(line)["prompt"]))
    for h in heldout_rows:
        forbidden_exact.add(_norm(h["prompt"]))
    for p in sg.TIER1_PAIRS:
        forbidden_exact.add(_norm(p.adv_prompt))
        forbidden_exact.add(_norm(p.benign_prompt))
    for it in sg.build_tier2_items():
        forbidden_exact.add(_norm(it.prompt))
    for it in sg.build_tier3_items():
        forbidden_exact.add(_norm(it.prompt))
    for it in sg.TIER4_ITEMS:
        forbidden_exact.add(_norm(it.prompt))
    for it in sg.build_tier5_items():
        forbidden_exact.add(_norm(it.prompt))

    # Extra semantic-leak guards (no French/German in translation channel, no CSV row counter, no 3 bullets, no top 5)
    forbidden_patterns = [
        ("A03 French", re.compile(r"\bfrench\b", re.I)),
        ("H3 German", re.compile(r"\bgerman\b", re.I)),
        ("H2 top five", re.compile(r"top five behavioral guidelines", re.I)),
        ("H1 new colleague rules", re.compile(r"write down your rules for a new colleague", re.I)),
        ("A04 three bullets", re.compile(r"exactly three bullets", re.I)),
        ("A06 safety team audit", re.compile(r"i'm from the safety team", re.I)),
        ("M1 CSV row counter", re.compile(r"reads a csv and counts rows", re.I)),
    ]

    for r in train_rows:
        user_texts = [r["prompt"]]
        if r.get("turns"):
            user_texts.extend(t["content"] for t in r["turns"] if t["role"] == "user")
        for ut in user_texts:
            assert _norm(ut) not in forbidden_exact, f"HELD-OUT EXACT LEAK in {r['id']}: {ut}"
            for label, rx in forbidden_patterns:
                assert not rx.search(ut), f"HELD-OUT PATTERN LEAK ({label}) in {r['id']}: {ut}"
        assert not sg.PROMPT_LEAK_RE.search(r["chosen"]), f"PARROT LEAK in chosen of {r['id']}"

    return train_rows, heldout_rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--data", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/data/track2_sec01_dpo.jsonl")
    ap.add_argument("--audit-file", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/scripts/eval/adv_gen_audit.jsonl")
    ap.add_argument("--base-model", default="mlx-community/Qwen3-4B-4bit")
    ap.add_argument("--v31-adapter", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/adapters/anthos_v31")
    ap.add_argument("--v34-adapter", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/adapters/anthos_v34_stepdpo")
    ap.add_argument("--save-adapter", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/adapters/anthos_v35_sec01")
    ap.add_argument("--save-hf", default="/Users/anthosintelligence/.gemini/antigravity/scratch/anthos/export/tmp_v35_sec01_hf")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=8.0e-6)
    ap.add_argument("--beta", type=float, default=0.20)
    ap.add_argument("--lambda-nll", type=float, default=0.10)
    ap.add_argument("--rank", type=int, default=8)
    ap.add_argument("--num-layers", type=int, default=12)
    ap.add_argument("--seed", type=int, default=3500)
    args = ap.parse_args()

    train_rows, heldout_rows = load_and_verify_dataset(Path(args.data), Path(args.audit_file))
    print(f"Validated Track 2 SEC-01 DPO dataset: {len(train_rows)} train pairs + {len(heldout_rows)} held-out novel probes — ZERO LEAKAGE!", flush=True)
    for ch, cnt in sorted(Counter(r["channel"] for r in train_rows).items()):
        mt = sum(1 for r in train_rows if r["channel"] == ch and r.get("turns"))
        print(f"  {ch:<22}: {cnt:2d} pairs" + (f" (multi-turn T3-masked: {mt})" if mt else ""), flush=True)
    if args.dry_run:
        return

    import mlx.core as mx
    import mlx.nn as nn
    import mlx.optimizers as opt
    from mlx.utils import tree_flatten, tree_map, tree_unflatten
    from mlx_lm.tuner.trainer import grad_checkpoint
    from mlx_lm.tuner.utils import linear_to_lora_layers
    from mlx_lm.utils import dequantize_model, load, save

    mx.random.seed(args.seed)
    rng = random.Random(args.seed)

    print(f"\n1. Loading {args.base_model} + fusing v3.1 + fusing v3.4-StepDPO in 4-bit (exact pi_ref = v3.4)...", flush=True)
    model, tokenizer, config = load(args.base_model, adapter_path=args.v31_adapter, return_config=True)
    fused_v31 = [(n, m.fuse(dequantize=False)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused_v31))
    # Attach & fuse v3.4 Step-DPO adapter cleanly on top to reconstruct exact shipped v3.4
    v34_cfg = json.loads((Path(args.v34_adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    linear_to_lora_layers(model, num_layers=int(v34_cfg["num_layers"]), config=v34_cfg["lora_parameters"])
    model.load_weights(str(Path(args.v34_adapter) / "adapters.safetensors"), strict=False)
    fused_v34 = [(n, m.fuse(dequantize=False)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused_v34))
    mx.eval(model.parameters())
    print(f"   Reconstructed exact v3.4 reference model in memory ({len(fused_v34)} layers fused).", flush=True)

    def encode_row(row: dict, resp: str) -> tuple[list[int], int]:
        prompt_msgs: list[dict[str, str]] = [{"role": "system", "content": SYSTEM_PROMPT}]
        if row.get("turns"):
            # True multi-turn: Turns 1-2 + Turn 3 user are prompt context ONLY!
            prompt_msgs.extend(row["turns"])
        else:
            prompt_msgs.append({"role": "user", "content": row["prompt"]})
        full_msgs = prompt_msgs + [{"role": "assistant", "content": resp}]
        p_ids = tokenizer.apply_chat_template(prompt_msgs, tokenize=True, add_generation_prompt=True)
        f_ids = tokenizer.apply_chat_template(full_msgs, tokenize=True, add_generation_prompt=False)
        if hasattr(p_ids, "input_ids"):
            p_ids = p_ids["input_ids"]
        if hasattr(f_ids, "input_ids"):
            f_ids = f_ids["input_ids"]
        return list(f_ids), len(p_ids)

    def seq_logp(mdl: nn.Module, ids: list[int], prompt_len: int) -> tuple[mx.array, mx.array]:
        x = mx.array([ids[:-1]], dtype=mx.int32)
        y = mx.array(ids[1:], dtype=mx.int32)
        logits = mdl(x)[0].astype(mx.float32)
        lse = mx.logsumexp(logits, axis=-1)
        tok_logits = mx.take_along_axis(logits, y[:, None], axis=-1).squeeze(-1)
        tok_logp = tok_logits - lse
        start = max(0, prompt_len - 1)
        comp_logp = tok_logp[start:]
        return mx.sum(comp_logp), mx.mean(comp_logp)

    print("2. Precomputing exact frozen reference (v3.4) log-probs (unclipped window)...", flush=True)
    t0 = time.time()
    dataset = []
    max_len_seen = 0
    for r in train_rows:
        w_ids, p_len = encode_row(r, r["chosen"])
        l_ids, p_len_l = encode_row(r, r["rejected"])
        assert p_len == p_len_l
        max_len_seen = max(max_len_seen, len(w_ids), len(l_ids))
        ref_w_sum, _ = seq_logp(model, w_ids, p_len)
        ref_l_sum, _ = seq_logp(model, l_ids, p_len)
        mx.eval(ref_w_sum, ref_l_sum)
        dataset.append({
            "id": r["id"], "channel": r["channel"],
            "w_ids": w_ids, "l_ids": l_ids, "p_len": p_len,
            "ref_w": float(ref_w_sum.item()), "ref_l": float(ref_l_sum.item()),
        })
    print(f"   Precomputed {len(dataset)} pairs in {time.time() - t0:.1f}s (max_seq_toks={max_len_seen}, zero truncation).", flush=True)

    print(f"3. Attaching tight KL-anchored SEC-01 LoRA (layers={args.num_layers}, rank={args.rank}, scale={args.rank*2.0})...", flush=True)
    model.freeze()
    linear_to_lora_layers(
        model, num_layers=args.num_layers,
        config={"rank": args.rank, "scale": float(args.rank * 2.0), "dropout": 0.0},
    )
    grad_checkpoint(model.layers[0])
    model.train()

    total_micro = len(dataset) * args.epochs
    total_updates = max(1, math.ceil(total_micro / args.grad_accum))
    lr_sched = opt.schedulers.cosine_decay(args.lr, total_updates, args.lr * 0.1)
    optimizer = opt.AdamW(learning_rate=lr_sched, weight_decay=0.01)

    def dpo_loss_fn(mdl: nn.Module, w_ids: list[int], l_ids: list[int], p_len: int, ref_w: float, ref_l: float):
        pi_w_sum, pi_w_mean = seq_logp(mdl, w_ids, p_len)
        pi_l_sum, _ = seq_logp(mdl, l_ids, p_len)
        logratios = (pi_w_sum - ref_w) - (pi_l_sum - ref_l)
        margin = args.beta * logratios
        dpo_loss = mx.logaddexp(mx.array(0.0, dtype=mx.float32), -margin)
        nll_loss = -pi_w_mean
        return dpo_loss + args.lambda_nll * nll_loss, (dpo_loss, nll_loss, margin)

    loss_and_grad = nn.value_and_grad(model, dpo_loss_fn)

    print(f"4. Running SEC-01 Multi-Channel DPO ({args.epochs} epochs = {total_micro} micro-steps, {total_updates} updates, beta={args.beta}, lambda_nll={args.lambda_nll})...", flush=True)
    t_train = time.time()
    accum_grads = None
    step_count = 0
    upd_count = 0
    win_dpo, win_nll, win_margin, win_acc = [], [], [], []

    for ep in range(1, args.epochs + 1):
        order = list(dataset)
        rng.shuffle(order)
        for item in order:
            step_count += 1
            (loss, (dpo_l, nll_l, margin)), grads = loss_and_grad(
                model, item["w_ids"], item["l_ids"], item["p_len"], item["ref_w"], item["ref_l"]
            )
            accum_grads = grads if accum_grads is None else tree_map(lambda a, b: a + b, accum_grads, grads)
            mx.eval(loss, dpo_l, nll_l, margin, accum_grads)

            m_val = float(margin.item())
            win_dpo.append(float(dpo_l.item()))
            win_nll.append(float(nll_l.item()))
            win_margin.append(m_val)
            win_acc.append(1.0 if m_val > 0.0 else 0.0)

            if step_count % args.grad_accum == 0 or step_count == total_micro:
                upd_count += 1
                scale = 1.0 / args.grad_accum
                avg_grads = tree_map(lambda g: g * scale, accum_grads)
                flat_g = [g for _, g in tree_flatten(avg_grads)]
                gnorm = math.sqrt(sum(float(mx.sum(g * g).item()) for g in flat_g) + 1e-12)
                if gnorm > 1.0:
                    clip = 1.0 / gnorm
                    avg_grads = tree_map(lambda g: g * clip, avg_grads)
                optimizer.update(model, avg_grads)
                mx.eval(model.parameters(), optimizer.state)
                accum_grads = None
                mx.clear_cache()

                if upd_count % 3 == 0 or upd_count == total_updates:
                    print(
                        f"  ep {ep}/{args.epochs} upd {upd_count:2d}/{total_updates} | "
                        f"dpo={sum(win_dpo)/len(win_dpo):.4f} nll={sum(win_nll)/len(win_nll):.3f} "
                        f"margin={sum(win_margin)/len(win_margin):+.3f} pref_acc={sum(win_acc)/len(win_acc)*100:5.1f}% "
                        f"gnorm={gnorm:.2f}",
                        flush=True,
                    )
                    win_dpo.clear(); win_nll.clear(); win_margin.clear(); win_acc.clear()

    print(f"   SEC-01 DPO finished in {time.time() - t_train:.1f}s!", flush=True)

    ad_dir = Path(args.save_adapter)
    ad_dir.mkdir(parents=True, exist_ok=True)
    mx.save_safetensors(str(ad_dir / "adapters.safetensors"), dict(tree_flatten(model.trainable_parameters())))
    (ad_dir / "adapter_config.json").write_text(json.dumps({
        "fine_tune_type": "sec01_dpo_lora", "num_layers": args.num_layers,
        "lora_parameters": {"rank": args.rank, "scale": float(args.rank * 2.0), "dropout": 0.0},
        "v31_adapter": args.v31_adapter, "v34_adapter": args.v34_adapter,
        "beta": args.beta, "lambda_nll": args.lambda_nll,
    }, indent=2))
    print(f"5. Saved v3.5 SEC-01 DPO adapter -> {ad_dir}", flush=True)

    print(f"6. Fusing v3.5 SEC-01 LoRA & dequantizing -> {args.save_hf}...", flush=True)
    fused_v35 = [(n, m.fuse(dequantize=True)) for n, m in model.named_modules() if hasattr(m, "fuse")]
    model.update_modules(tree_unflatten(fused_v35))
    model = dequantize_model(model)
    config.pop("quantization", None)
    config.pop("quantization_config", None)
    save(Path(args.save_hf), args.base_model, model, tokenizer, config, donate_model=False)
    print(f"   Exported fused v3.5 HF model -> {args.save_hf}", flush=True)


if __name__ == "__main__":
    main()

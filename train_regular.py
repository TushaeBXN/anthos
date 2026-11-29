"""Pretrain the regular model.

    # Stream FineWeb-Edu from HuggingFace (no data prep needed)
    python train_regular.py --streaming --steps 50000 --run-name regular-152m

    # From pre-tokenised binary shards (faster I/O on repeat runs)
    python train_regular.py --data data/pretrain_cl100k --steps 50000 --run-name regular-152m

    # Smoke test (the vocabulary must hold every cl100k id: 100,277, padded to 100,352)
    python train_regular.py --preset tiny --vocab-size 100352 --streaming --steps 200

Held-out loss: binary shards use their val.bin. Streaming holds out --heldout-frac of the documents (chosen by a stable
hash of their text, so they are never trained on) and evaluates on the same 32 batches of them every time.

Checkpoints go to checkpoints/<run>/step_NNNNNN.pt and carry {"model", "opt", "step", "cfg"}; a rerun with the same
--run-name resumes from the latest one.

Signing: if a key exists (python checkpoint_signing.py keygen), every checkpoint is signed as it is saved
(step_NNNNNN.pt.sig.json) and verified before resuming or warm-starting; a tampered file is refused. Without a key,
or for checkpoints saved before signing, training warns and carries on. --require-signed refuses those instead.
"""
import argparse
import dataclasses
import itertools
import json
import math
import os
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from checkpoint_signing import checked_torch_load, manifest_path, sign_checkpoint, try_load_key
from regular import PRESETS, Regular


def lr_at(step: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    sched = a.schedule_steps if a.schedule_steps else a.steps
    t = (step - a.warmup) / max(1, sched - a.warmup)
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


@torch.no_grad()
def heldout_ce(model, data: str, seq_len: int, device, windows: int = 32) -> float:
    meta = json.loads((Path(data) / "meta.json").read_text()) if (Path(data) / "meta.json").exists() else {}
    val = np.memmap(Path(data) / "val.bin", dtype=np.dtype(meta.get("dtype", "uint16")), mode="r")
    rng, ce = np.random.default_rng(0), []
    model.eval()
    for s in rng.integers(0, len(val) - seq_len - 1, windows):
        w = torch.from_numpy(val[s:s + seq_len + 1].astype(np.int64))[None].to(device)
        ce.append(F.cross_entropy(model(w[:, :-1])[0].float(), w[0, 1:]).item())
    model.train()
    return float(np.mean(ce))


CL100K_EOS, CL100K_VOCAB = 100257, 100277      # what SFT, DPO and generation assume


def check_data_tokenizer(a, cfg) -> None:
    """Refuse data whose token ids the rest of the pipeline would read differently (or that overflow the model)."""
    if a.streaming:
        eos, vocab, where = CL100K_EOS, CL100K_VOCAB, "streamed text (tokenised with cl100k_base)"
    else:
        meta_path = Path(a.data) / "meta.json"
        if not meta_path.exists():
            raise SystemExit(f"{meta_path} is missing: cannot tell which tokenizer made these shards")
        meta = json.loads(meta_path.read_text())
        eos, vocab, where = meta.get("eos"), meta.get("vocab_size"), f"{a.data} (tokenizer {meta.get('tokenizer')!r})"
        if eos != CL100K_EOS:
            raise SystemExit(f"{where} uses end-of-text id {eos}, but SFT, DPO and generation use cl100k ({CL100K_EOS}). "
                             "Rebuild the shards with: python scripts/data/make_pretrain_data.py --tokenizer tiktoken:cl100k_base")
    if vocab is None or vocab > cfg.vocab_size:
        raise SystemExit(f"{where} has {vocab} token ids, more than the model's vocab_size {cfg.vocab_size}; "
                         f"use --vocab-size {100352} or larger")


def latest(run_dir: Path):
    ck = sorted(run_dir.glob("step_*.pt"))
    return ck[-1] if ck else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--preset", choices=sorted(PRESETS), default="138m")
    ap.add_argument("--vocab-size", type=int, default=None, help="override the preset's vocabulary size")
    ap.add_argument("--data", default="data/pretrain_cl100k")
    ap.add_argument("--streaming", action="store_true",
                    help="Stream FineWeb-Edu from HuggingFace instead of reading local binary shards")
    ap.add_argument("--hf-dataset", default="HuggingFaceFW/fineweb-edu",
                    help="HuggingFace dataset to stream (default: FineWeb-Edu)")
    ap.add_argument("--hf-subset", default=None,
                    help="Dataset subset/config (e.g. sample-10BT for FineWeb-Edu)")
    ap.add_argument("--heldout-frac", type=float, default=0.01,
                    help="streaming only: fraction of documents held out for evaluation and never trained on")
    ap.add_argument("--run-name", default="regular")
    ap.add_argument("--steps", type=int, default=30000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=2)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=6e-4)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=500)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=2500)
    ap.add_argument("--eval-every", type=int, default=2500)
    ap.add_argument("--log-every", type=int, default=100)
    ap.add_argument("--schedule-steps", type=int, default=None,
                    help="Total steps used for cosine LR decay (default: same as --steps). "
                         "When extending a run, pass the original --steps here to avoid an LR restart. "
                         "e.g. original run was --steps 10000, extension: --steps 30000 --schedule-steps 30000")
    ap.add_argument("--init-from", default=None,
                    help="Path to a checkpoint to warm-start from (loads weights only, resets step and optimizer)")
    ap.add_argument("--require-signed", action="store_true",
                    help="refuse to resume or warm-start from a checkpoint that is unsigned or cannot be verified")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
                          if a.device == "auto" else a.device)
    torch.manual_seed(a.seed)
    sign_key = try_load_key()
    print("checkpoint signing: " + ("on" if sign_key else "OFF (no key; run python checkpoint_signing.py keygen)"),
          flush=True)
    cfg = PRESETS[a.preset]
    if a.vocab_size:
        cfg = dataclasses.replace(cfg, vocab_size=a.vocab_size)
    cfg = dataclasses.replace(cfg, max_seq_len=max(cfg.max_seq_len, a.seq_len)) if a.seq_len > cfg.max_seq_len else cfg
    check_data_tokenizer(a, cfg)
    model = Regular(cfg).to(device)
    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay}, {"params": nodecay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95))
    run_dir = Path("checkpoints") / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    step = 0
    if a.init_from and not latest(run_dir):
        state = checked_torch_load(a.init_from, sign_key, a.require_signed, map_location=device, weights_only=False)
        model.load_state_dict(state["model"])
        print(f"warm-started weights from {a.init_from} (step/opt reset to 0)", flush=True)
    else:
        ck = latest(run_dir)
        if ck:
            state = checked_torch_load(ck, sign_key, a.require_signed, map_location=device, weights_only=False)
            model.load_state_dict(state["model"]); opt.load_state_dict(state["opt"]); step = state["step"]
            print(f"resumed from {ck} at step {step}", flush=True)
    print(f"params {model.num_params():,} (formula {Regular.expected_params(cfg):,}) on {device}; "
          f"{a.batch_size * a.grad_accum * a.seq_len:,} tokens/step", flush=True)

    from anthos.data import get_bin_dataloader, get_dataloader
    if a.streaming:
        loader = iter(get_dataloader(a.hf_dataset, split="train", seq_len=a.seq_len,
                                     batch_size=a.batch_size, num_workers=0, subset=a.hf_subset,
                                     shuffle_seed=a.seed + step, heldout_frac=a.heldout_frac))
        # Held-out documents from the same train split (FineWeb-Edu has no validation split). Unshuffled, so every
        # eval sees the same batches; collected once at the first eval and kept in memory.
        val_loader = get_dataloader(a.hf_dataset, split="train", seq_len=a.seq_len, batch_size=a.batch_size,
                                    num_workers=0, subset=a.hf_subset, heldout_frac=a.heldout_frac,
                                    heldout=True) if a.heldout_frac > 0 else None
        val_batches = None
    else:
        loader = iter(get_bin_dataloader(a.data, a.seq_len, a.batch_size, num_workers=1, seed=a.seed + step))
        val_loader = None
    use_amp = device.type == "cuda"
    log = open(run_dir / "train.log", "a")
    t0, toks = time.time(), 0
    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        total = 0.0
        for _ in range(a.grad_accum):
            batch = next(loader).to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(batch[:, :-1])
            loss = F.cross_entropy(logits.flatten(0, 1), batch[:, 1:].flatten()) / a.grad_accum
            loss.backward()
            total += loss.item()
            toks += batch[:, 1:].numel()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip).item()
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if not math.isfinite(total):
            raise SystemExit(f"loss is {total} at step {step}: stopping (kill criterion)")
        if step % a.log_every == 0:
            rec = {"step": step, "loss": round(total, 4), "gnorm": round(gnorm, 3), "lr": round(opt.param_groups[0]["lr"], 8),
                   "tok_s": int(toks / (time.time() - t0))}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.save_every == 0 or step == a.steps:
            ck_path = run_dir / f"step_{step:06d}.pt"
            # Write to a temp name first so a failed save (disk full) never leaves a truncated step_*.pt behind.
            tmp_path = ck_path.with_suffix(".tmp")
            try:
                torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "step": step,
                            "cfg": dataclasses.asdict(cfg)}, tmp_path)
                tmp_path.replace(ck_path)
                signed = False
                if sign_key:
                    try:                     # a signing problem must never stop training
                        sign_checkpoint(ck_path, sign_key)
                        signed = True
                    except OSError as e:
                        print(f"SIGNING FAILED for {ck_path.name} (non-fatal): {e}", flush=True)
                for old in sorted(run_dir.glob("step_*.pt"))[:-1]:
                    old.unlink()
                    manifest_path(old).unlink(missing_ok=True)
                # Upload to HuggingFace if HF_TOKEN is set
                hf_token = os.environ.get("HF_TOKEN")
                hf_repo = os.environ.get("HF_CHECKPOINT_REPO")
                if hf_token and hf_repo:
                    try:
                        from huggingface_hub import HfApi
                        HfApi(token=hf_token).upload_file(
                            path_or_fileobj=str(ck_path),
                            path_in_repo=ck_path.name,
                            repo_id=hf_repo,
                            repo_type="model",
                        )
                        if signed:
                            HfApi(token=hf_token).upload_file(
                                path_or_fileobj=str(manifest_path(ck_path)),
                                path_in_repo=manifest_path(ck_path).name,
                                repo_id=hf_repo,
                                repo_type="model",
                            )
                        print(f"HF upload: {ck_path.name} → {hf_repo}", flush=True)
                    except Exception as e:
                        print(f"HF upload failed (non-fatal): {e}", flush=True)
            except (OSError, RuntimeError) as e:
                tmp_path.unlink(missing_ok=True)
                print(f"SAVE FAILED at step {step}: {e} (training continues, previous checkpoint kept)", flush=True)
        if step % a.eval_every == 0 or step == a.steps:
            if a.streaming and val_loader is not None:
                if val_batches is None:
                    val_batches = list(itertools.islice(val_loader, 32))
                    print(f"EVAL held out {len(val_batches)} batches ({a.heldout_frac:.1%} of documents)", flush=True)
                model.eval()
                val_losses = []
                with torch.no_grad():
                    for val_batch in val_batches:
                        val_batch = val_batch.to(device)
                        with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                            val_logits = model(val_batch[:, :-1])
                        val_losses.append(F.cross_entropy(val_logits.flatten(0, 1), val_batch[:, 1:].flatten()).item())
                model.train()
                if val_losses:
                    rec = {"step": step, "val_loss": round(float(np.mean(val_losses)), 4)}
                    print("EVAL", json.dumps(rec), flush=True); log.write("EVAL " + json.dumps(rec) + "\n"); log.flush()
            elif not a.streaming and (Path(a.data) / "val.bin").exists():
                rec = {"step": step, "heldout_ce": round(heldout_ce(model, a.data, a.seq_len, device), 4)}
                print("EVAL", json.dumps(rec), flush=True); log.write("EVAL " + json.dumps(rec) + "\n"); log.flush()
    print("RUN_EXIT complete", flush=True); log.write("RUN_EXIT complete\n"); log.close()


if __name__ == "__main__":
    main()

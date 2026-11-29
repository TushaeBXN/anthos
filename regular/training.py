"""Pieces every regular-model trainer shares (pretraining, SFT, DPO), so the three cannot drift apart.

    save_checkpoint   atomic write -> sign (if a key exists) -> prune older checkpoints -> optional HF upload
    latest            newest step_*.pt in a run directory
    PROMPT_*          the instruction format SFT trains on, DPO prefers within, and generation prompts with
"""
from __future__ import annotations

import os
from pathlib import Path

import torch

from checkpoint_signing import manifest_path, sign_checkpoint

# ── Instruction format ───────────────────────────────────────────────────────
PROMPT_PREFIX = "### Instruction:\n"
PROMPT_SUFFIX = "\n\n### Response:\n"
EOS_ID = 100257                      # <|endoftext|> in cl100k_base


def format_prompt(instruction: str) -> str:
    return PROMPT_PREFIX + instruction + PROMPT_SUFFIX


# ── Checkpoints ──────────────────────────────────────────────────────────────

def latest(run_dir: Path) -> Path | None:
    ck = sorted(Path(run_dir).glob("step_*.pt"))
    return ck[-1] if ck else None


def save_checkpoint(run_dir: Path, step: int, payload: dict, sign_key: bytes | None,
                    hf_subdir: str | None = None, log=None) -> Path | None:
    """
    Write checkpoints/<run>/step_NNNNNN.pt safely. Returns the path, or None if the save failed (training goes on and
    the previous checkpoint is kept). A temp file means a failed save (disk full) never leaves a truncated step_*.pt;
    older checkpoints and their manifests are removed only after the new one is in place.

    With HF_TOKEN and HF_CHECKPOINT_REPO set, the checkpoint (and its manifest) is uploaded, into hf_subdir if given.
    Pretraining uploads to the repo root; SFT and DPO pass their run name so their step_*.pt never overwrite it.
    """
    log = log or (lambda msg: print(msg, flush=True))
    run_dir = Path(run_dir)
    ck_path = run_dir / f"step_{step:06d}.pt"
    tmp_path = ck_path.with_suffix(".tmp")
    try:
        torch.save(payload, tmp_path)
        tmp_path.replace(ck_path)
    except (OSError, RuntimeError) as e:
        tmp_path.unlink(missing_ok=True)
        log(f"SAVE FAILED at step {step}: {e} (training continues, previous checkpoint kept)")
        return None

    signed = False
    if sign_key:
        try:                                   # a signing problem must never stop training
            sign_checkpoint(ck_path, sign_key)
            signed = True
        except OSError as e:
            log(f"SIGNING FAILED for {ck_path.name} (non-fatal): {e}")
    for old in sorted(run_dir.glob("step_*.pt"))[:-1]:
        old.unlink()
        manifest_path(old).unlink(missing_ok=True)

    hf_token, hf_repo = os.environ.get("HF_TOKEN"), os.environ.get("HF_CHECKPOINT_REPO")
    if hf_token and hf_repo:
        try:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_token)
            files = [ck_path] + ([manifest_path(ck_path)] if signed else [])
            for f in files:
                api.upload_file(path_or_fileobj=str(f), repo_id=hf_repo, repo_type="model",
                                path_in_repo=f"{hf_subdir}/{f.name}" if hf_subdir else f.name)
            log(f"HF upload: {ck_path.name} → {hf_repo}")
        except Exception as e:
            log(f"HF upload failed (non-fatal): {e}")
    return ck_path

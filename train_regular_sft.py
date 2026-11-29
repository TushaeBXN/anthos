"""SFT fine-tuning for the Regular pretrained model.

    # Recommended: Alpaca + Dolly mix (~66k examples, ~$0.10)
    python train_regular_sft.py \\
        --init-from checkpoints/regular-fw2/step_030000.pt \\
        --run-name regular-sft \\
        --datasets alpaca dolly \\
        --steps 2000 --lr 2e-5

    # Larger: OpenHermes (1M examples, better capability)
    python train_regular_sft.py \\
        --init-from checkpoints/regular-fw2/step_030000.pt \\
        --run-name regular-sft-oh \\
        --datasets openhermes \\
        --steps 5000 --lr 2e-5

Checkpoints go to checkpoints/<run>/step_NNNNNN.pt, saved like pretraining (atomic, signed if a key exists, older ones
pruned). The --init-from checkpoint and any resumed checkpoint are verified before loading; --require-signed refuses
unsigned ones. Loss is computed ONLY on response tokens — instruction tokens are masked out. Examples longer than
--seq-len are skipped and counted; if none fit, the run stops instead of hanging.

Prompt format (Anthos):
    ### Instruction:
    {instruction}

    ### Response:
    {response}<|endoftext|>
"""
import argparse
import dataclasses
import json
import math
import random
import time
from pathlib import Path
from typing import Iterator

import tiktoken
import torch
import torch.nn.functional as F
from datasets import load_dataset

from checkpoint_signing import checked_torch_load, try_load_key
from regular import Regular, RegularConfig
from regular.training import EOS_ID, format_prompt, latest, save_checkpoint


def format_alpaca(ex: dict) -> tuple[str, str] | None:
    instruction = ex.get("instruction", "").strip()
    inp = ex.get("input", "").strip()
    response = ex.get("output", "").strip()
    if not instruction or not response:
        return None
    if inp:
        instruction = f"{instruction}\n\nInput: {inp}"
    return instruction, response


def format_dolly(ex: dict) -> tuple[str, str] | None:
    instruction = ex.get("instruction", "").strip()
    context = ex.get("context", "").strip()
    response = ex.get("response", "").strip()
    if not instruction or not response:
        return None
    if context:
        instruction = f"{instruction}\n\nContext: {context}"
    return instruction, response


def format_openhermes(ex: dict) -> tuple[str, str] | None:
    convs = ex.get("conversations", [])
    user = next((c["value"] for c in convs if c.get("from") in ("human", "user")), None)
    asst = next((c["value"] for c in convs if c.get("from") in ("gpt", "assistant")), None)
    if not user or not asst:
        return None
    return user.strip(), asst.strip()


def format_openorca(ex: dict) -> tuple[str, str] | None:
    system = ex.get("system_prompt", "").strip()
    question = ex.get("question", "").strip()
    response = ex.get("response", "").strip()
    if not question or not response:
        return None
    inst = (system + "\n\n" + question).strip() if system else question
    return inst, response


def format_tulu_code(ex: dict) -> tuple[str, str] | None:
    messages = ex.get("messages", [])
    user = next((m.get("content", "") for m in messages if m.get("role") == "user"), None)
    asst = next((m.get("content", "") for m in messages if m.get("role") == "assistant"), None)
    if not user or not asst:
        return None
    return user.strip(), asst.strip()


def format_hermes_agent(ex: dict) -> tuple[str, str] | None:
    convs = ex.get("conversations", [])
    # Skip system and tool turns — take first human → gpt exchange only
    human = next((c.get("value", "") for c in convs if c.get("from") == "human"), None)
    gpt   = next((c.get("value", "") for c in convs if c.get("from") == "gpt"), None)
    if not human or not gpt:
        return None
    # Strip <think> blocks if present — keep the action/response only
    import re as _re
    gpt_clean = _re.sub(r"<think>.*?</think>", "", gpt, flags=_re.DOTALL).strip()
    if not gpt_clean:
        gpt_clean = gpt.strip()
    return human.strip(), gpt_clean


def format_math_reasoning(ex: dict) -> tuple[str, str] | None:
    prompt    = ex.get("prompt", "").strip()
    reasoning = ex.get("reasoning", "").strip()
    if not prompt or not reasoning:
        return None
    return prompt, reasoning


def format_acereason_code(ex: dict) -> tuple[str, str] | None:
    inp = ex.get("input", "").strip()
    out = ex.get("output", "").strip()
    if not inp or not out:
        return None
    return inp, out


def format_cybersec_qa(ex: dict) -> tuple[str, str] | None:
    q = ex.get("question", ex.get("prompt", "")).strip()
    a = ex.get("answer", ex.get("response", ex.get("output", ""))).strip()
    if not q or not a:
        return None
    return q, a


def format_hermes_funcall(ex: dict) -> tuple[str, str] | None:
    """NousResearch hermes-function-calling-v1 — teaches JSON tool-call format."""
    convs = ex.get("conversations", [])
    system = next((c.get("value", "") for c in convs if c.get("from") == "system"), "")
    human  = next((c.get("value", "") for c in convs if c.get("from") in ("human", "user")), None)
    gpt    = next((c.get("value", "") for c in convs if c.get("from") in ("gpt", "assistant")), None)
    if not human or not gpt:
        return None
    inst = (system.strip() + "\n\n" + human.strip()).strip() if system else human.strip()
    return inst, gpt.strip()


def _parse_local_line(line: str) -> tuple[str, str] | None:
    """Parse one JSONL line — handles {instruction,response} and ShareGPT {conversations} formats."""
    try:
        ex = json.loads(line)
    except Exception:
        return None
    # ShareGPT format: {conversations: [{from, value}]}
    if "conversations" in ex:
        convs = ex["conversations"]
        system = next((c.get("value", "") for c in convs if c.get("from") == "system"), "")
        human  = next((c.get("value", "") for c in convs if c.get("from") in ("human", "user")), None)
        gpt    = next((c.get("value", "") for c in convs if c.get("from") in ("gpt", "assistant")), None)
        if not human or not gpt:
            return None
        inst = (system.strip() + "\n\n" + human.strip()).strip() if system else human.strip()
        return inst, gpt.strip()
    # Flat format: {instruction, response} or {instruction, output}
    inst = ex.get("instruction", "").strip()
    resp = ex.get("response", ex.get("output", "")).strip()
    if inst and resp:
        return inst, resp
    return None


DATASET_CONFIGS = {
    # ── existing ──────────────────────────────────────────────────────────────
    "alpaca":        ("yahma/alpaca-cleaned",                              "train",              format_alpaca),
    "dolly":         ("databricks/databricks-dolly-15k",                   "train",              format_dolly),
    "openhermes":    ("teknium/OpenHermes-2.5",                            "train",              format_openhermes),
    # ── 1B SFT additions ─────────────────────────────────────────────────────
    "openorca":      ("Open-Orca/OpenOrca",                                "train",              format_openorca),
    "tulu_code":     ("allenai/tulu-3-sft-personas-code",                  "train",              format_tulu_code),
    "hermes_agent":  ("lambda/hermes-agent-reasoning-traces",              "train_kimi",         format_hermes_agent),
    "math_cot":      ("Scale-or-Reason/math-reasoning-ift-pairs",          "reasoning_ift_pairs",format_math_reasoning),
    "ace_code":      ("Superskyyy/AceReason-1.1-SFT-Code-Stratified-Downsampled-650k", "train", format_acereason_code),
    # ── local JSONL ───────────────────────────────────────────────────────────
    "cybersec_qa":   ("rezaduty/cybersecurity-qa-v2",           "train", format_cybersec_qa),
    "funcall":       ("NousResearch/hermes-function-calling-v1", "train", format_hermes_funcall),
    "distill":       None,  # local JSONL — path set via --distill-data (kept for back-compat)
    "local":         None,  # one or more local JSONL paths — set via --local-data
}


def load_examples(dataset_names: list[str], distill_data: str | None = None,
                  local_data: list[str] | None = None) -> list[tuple[str, str]]:
    examples = []
    for name in dataset_names:
        if name == "distill":
            paths = [distill_data] if distill_data else []
            if not paths:
                raise ValueError("--distill-data path required when using --datasets distill")
        elif name == "local":
            paths = local_data or []
            if not paths:
                raise ValueError("--local-data path(s) required when using --datasets local")
        else:
            paths = []

        if paths:
            for path in paths:
                print(f"Loading local JSONL from {path}...", flush=True)
                before = len(examples)
                with open(path) as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        result = _parse_local_line(line)
                        if result:
                            examples.append(result)
                print(f"  +{len(examples) - before} examples", flush=True)
            continue

        hf_id, split, fmt = DATASET_CONFIGS[name]
        print(f"Loading {name} ({hf_id})...", flush=True)
        ds = load_dataset(hf_id, split=split)
        before = len(examples)
        for ex in ds:
            result = fmt(ex)
            if result:
                examples.append(result)
        print(f"  +{len(examples) - before} examples", flush=True)
    random.shuffle(examples)
    print(f"Total: {len(examples)} examples", flush=True)
    return examples


def tokenize(tok: tiktoken.Encoding, instruction: str, response: str, seq_len: int
             ) -> tuple[torch.Tensor, torch.Tensor] | None:
    prompt_ids = tok.encode_ordinary(format_prompt(instruction))
    response_ids = tok.encode_ordinary(response) + [EOS_ID]

    all_ids = prompt_ids + response_ids
    if len(all_ids) > seq_len + 1:
        return None  # too long — skip

    # Pad to seq_len + 1 with EOS
    pad = [EOS_ID] * (seq_len + 1 - len(all_ids))
    all_ids = all_ids + pad

    tokens = torch.tensor(all_ids, dtype=torch.long)
    x = tokens[:-1]           # input
    y = tokens[1:].clone()    # target (shifted)

    # Mask prompt tokens and padding in labels
    n_prompt = len(prompt_ids)
    y[:n_prompt - 1] = -100              # mask prompt (shifted: predict from last prompt token)
    response_end = n_prompt + len(response_ids)
    y[response_end - 1:] = -100          # mask padding after EOS

    return x, y


def count_fitting(tok: tiktoken.Encoding, examples: list, seq_len: int, sample: int = 2000, seed: int = 0) -> tuple[int, int]:
    """(fit, checked) on a random sample: how many examples fit in seq_len. Reported before training starts."""
    idx = random.Random(seed).sample(range(len(examples)), min(sample, len(examples)))
    return sum(tokenize(tok, *examples[i], seq_len) is not None for i in idx), len(idx)


def batches(tok: tiktoken.Encoding, examples: list, seq_len: int, batch_size: int,
            seed: int = 0) -> Iterator[tuple[torch.Tensor, torch.Tensor]]:
    rng = random.Random(seed)
    while True:
        order = list(range(len(examples)))
        rng.shuffle(order)
        xs, ys = [], []
        used = 0
        for i in order:
            inst, resp = examples[i]
            result = tokenize(tok, inst, resp, seq_len)
            if result is None:
                continue
            used += 1
            xs.append(result[0]); ys.append(result[1])
            if len(xs) == batch_size:
                yield torch.stack(xs), torch.stack(ys)
                xs, ys = [], []
        if used < batch_size:       # a whole pass could not fill one batch: looping again would hang forever
            raise SystemExit(f"only {used} of {len(examples)} examples fit in --seq-len {seq_len}; "
                             "raise --seq-len, lower --batch-size, or use shorter data")


def lr_at(step: int, a) -> float:
    if step < a.warmup:
        return a.lr * (step + 1) / a.warmup
    t = (step - a.warmup) / max(1, a.steps - a.warmup)
    return a.lr * (a.min_lr_frac + (1 - a.min_lr_frac) * 0.5 * (1 + math.cos(math.pi * min(1.0, t))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--init-from", required=True,
                    help="Pretrained checkpoint to fine-tune from")
    ap.add_argument("--run-name", default="regular-sft")
    ap.add_argument("--datasets", nargs="+", default=["alpaca", "dolly"],
                    choices=list(DATASET_CONFIGS.keys()),
                    help="One or more SFT datasets to mix")
    ap.add_argument("--distill-data", default=None,
                    help="Path to distillation JSONL (required when --datasets includes distill)")
    ap.add_argument("--local-data", nargs="+", default=None, metavar="PATH",
                    help="One or more local JSONL paths (required when --datasets includes local). "
                         "Supports {instruction,response} and ShareGPT {conversations} formats.")
    ap.add_argument("--steps", type=int, default=2000)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--seq-len", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--min-lr-frac", type=float, default=0.1)
    ap.add_argument("--warmup", type=int, default=100)
    ap.add_argument("--weight-decay", type=float, default=0.1)
    ap.add_argument("--clip", type=float, default=1.0)
    ap.add_argument("--save-every", type=int, default=500)
    ap.add_argument("--log-every", type=int, default=10)
    ap.add_argument("--require-signed", action="store_true",
                    help="refuse to start from or resume a checkpoint that is unsigned or cannot be verified")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="auto")
    a = ap.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")
                          if a.device == "auto" else a.device)
    torch.manual_seed(a.seed)
    random.seed(a.seed)

    run_dir = Path("checkpoints") / a.run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    # Resume from SFT checkpoint if one exists, otherwise load pretrained
    sign_key = try_load_key()
    ck = latest(run_dir)
    src = ck or a.init_from
    state = checked_torch_load(src, sign_key, a.require_signed, map_location=device, weights_only=False)
    cfg = RegularConfig(**state["cfg"])
    if a.seq_len > cfg.max_seq_len:
        raise SystemExit(f"--seq-len {a.seq_len} is longer than the checkpoint's max_seq_len {cfg.max_seq_len}")
    model = Regular(cfg).to(device)
    model.load_state_dict(state["model"])

    decay = [p for n, p in model.named_parameters() if p.ndim >= 2]
    nodecay = [p for n, p in model.named_parameters() if p.ndim < 2]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.weight_decay},
                              {"params": nodecay, "weight_decay": 0.0}],
                             lr=a.lr, betas=(0.9, 0.95))

    step = 0
    if ck:
        opt.load_state_dict(state["opt"]); step = state["step"]
        print(f"resumed from {ck} at step {step}", flush=True)
    else:
        print(f"loaded pretrained weights from {a.init_from}", flush=True)
    print(f"params {model.num_params():,} on {device}", flush=True)

    tok = tiktoken.get_encoding("cl100k_base")
    examples = load_examples(a.datasets, distill_data=a.distill_data, local_data=a.local_data)
    fit, checked = count_fitting(tok, examples, a.seq_len, seed=a.seed)
    print(f"{fit}/{checked} sampled examples fit in --seq-len {a.seq_len} "
          f"({100 * fit / max(checked, 1):.1f}%; the rest are skipped)", flush=True)
    loader = batches(tok, examples, a.seq_len, a.batch_size, seed=a.seed + step)   # fresh order after a resume
    use_amp = device.type == "cuda"
    log = open(run_dir / "train.log", "a")
    t0, resp_toks = time.time(), 0

    while step < a.steps:
        for g in opt.param_groups:
            g["lr"] = lr_at(step, a)
        total = 0.0
        for _ in range(a.grad_accum):
            x, y = next(loader)
            x, y = x.to(device), y.to(device)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=use_amp):
                logits = model(x)
            # Same as pretraining: no float32 copy of the (B, T, 100K) logits (about 3 GB at 16 x 512).
            loss = F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100) / a.grad_accum
            loss.backward()
            total += loss.item()
            resp_toks += (y != -100).sum().item()
        gnorm = torch.nn.utils.clip_grad_norm_(model.parameters(), a.clip).item()
        opt.step(); opt.zero_grad(set_to_none=True)
        step += 1
        if not math.isfinite(total):
            raise SystemExit(f"loss is {total} at step {step}: stopping")
        if step % a.log_every == 0:
            rec = {"step": step, "loss": round(total, 4), "gnorm": round(gnorm, 3),
                   "lr": round(opt.param_groups[0]["lr"], 8),
                   "resp_tok_s": int(resp_toks / (time.time() - t0))}
            print(json.dumps(rec), flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
        if step % a.save_every == 0 or step == a.steps:
            save_checkpoint(run_dir, step, {"model": model.state_dict(), "opt": opt.state_dict(),
                                            "step": step, "cfg": dataclasses.asdict(cfg)},
                            sign_key, hf_subdir=a.run_name)
    print("RUN_EXIT complete", flush=True); log.write("RUN_EXIT complete\n"); log.close()


if __name__ == "__main__":
    main()

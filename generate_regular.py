"""
generate_regular.py — Inference for the Regular pretrained checkpoint.

    # Single prompt (completion mode)
    python generate_regular.py --prompt "Once upon a time"

    # Interactive REPL
    python generate_regular.py

    # Specific checkpoint
    python generate_regular.py --checkpoint checkpoints/regular-ts/step_001000.pt

    # Instruction format (after SFT/DPO), greedy decoding
    python generate_regular.py --checkpoint checkpoints/regular-dpo/step_001000.pt --instruct --temperature 0

The checkpoint is verified before loading when it is signed and a key exists (--require-signed refuses unsigned
ones). Padding ids past the tokenizer's vocabulary are never sampled.
"""
import argparse
import sys
import torch
import tiktoken
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from checkpoint_signing import checked_torch_load, try_load_key
from regular import Regular, RegularConfig
from regular.training import EOS_ID, format_prompt

TOKENIZER_VOCAB = 100277        # cl100k_base ids; RegularConfig pads the table to 100352, and the padding is untrained


def load_model(checkpoint_path: str, device: torch.device, require_signed: bool = False):
    ckpt = checked_torch_load(checkpoint_path, try_load_key(), require_signed, map_location="cpu", weights_only=False)
    cfg_dict = ckpt.get("cfg", {})
    cfg = RegularConfig(**cfg_dict) if cfg_dict else RegularConfig()
    model = Regular(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    model.eval()
    print(f"Loaded {checkpoint_path} | step {ckpt.get('step', '?')} | {model.num_params():,} params")
    return model, cfg


@torch.no_grad()
def generate(model, prompt_ids: list[int], max_new: int, temperature: float,
             top_k: int, device: torch.device) -> list[int]:
    """Returns prompt + new ids. temperature 0 means greedy; stops after <|endoftext|>."""
    ids = torch.tensor([prompt_ids], dtype=torch.long, device=device)
    for _ in range(max_new):
        ctx = ids[:, -model.cfg.max_seq_len:]
        logits = model(ctx)[0, -1, :].float()       # last position
        logits[TOKENIZER_VOCAB:] = -float("inf")    # padding ids: untrained and not decodable
        if temperature <= 0:
            next_id = int(logits.argmax())
        else:
            logits = logits / temperature
            if top_k:
                v, _ = torch.topk(logits, min(top_k, logits.size(-1)))
                logits[logits < v[-1]] = -float("inf")
            next_id = torch.multinomial(torch.softmax(logits, dim=-1), 1).item()
        ids = torch.cat([ids, torch.tensor([[next_id]], device=device)], dim=1)
        if next_id == EOS_ID:
            break
    return ids[0].tolist()


def completion_text(tok, prompt_ids: list[int], out: list[int]) -> str:
    """Decode only what the model added (never re-split the prompt), without special tokens."""
    return tok.decode([t for t in out[len(prompt_ids):] if t < EOS_ID])


def latest_checkpoint(run: str) -> str | None:
    ckpts = sorted(Path("checkpoints").glob(f"{run}/step_*.pt"))
    return str(ckpts[-1]) if ckpts else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--run", default="regular-ts")
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--instruct", action="store_true",
                    help="Wrap prompt in SFT instruction format (### Instruction / ### Response)")
    ap.add_argument("--max-new", type=int, default=200)
    ap.add_argument("--temperature", type=float, default=0.8, help="0 = greedy")
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--require-signed", action="store_true",
                    help="refuse a checkpoint that is unsigned or cannot be verified")
    a = ap.parse_args()

    device = torch.device(
        ("cuda" if torch.cuda.is_available()
         else "mps" if torch.backends.mps.is_available()
         else "cpu") if a.device == "auto" else a.device
    )

    ckpt_path = a.checkpoint or latest_checkpoint(a.run)
    if not ckpt_path:
        sys.exit(f"No checkpoint found in checkpoints/{a.run}/  — training still running?")

    model, cfg = load_model(ckpt_path, device, a.require_signed)
    tok = tiktoken.get_encoding("cl100k_base")

    def run_prompt(text: str):
        ids = tok.encode_ordinary(format_prompt(text) if a.instruct else text)
        out = generate(model, ids, a.max_new, a.temperature, a.top_k, device)
        # Instruct mode prints only the response; completion mode prints the prompt and its continuation.
        print(completion_text(tok, ids, out) if a.instruct else text + completion_text(tok, ids, out))
        print()

    if a.prompt:
        run_prompt(a.prompt)
        return

    # Interactive REPL
    print("Regular model — completion mode. Ctrl-C to quit.\n")
    while True:
        try:
            prompt = input(">>> ")
        except (KeyboardInterrupt, EOFError):
            break
        if prompt.strip():
            run_prompt(prompt)


if __name__ == "__main__":
    main()

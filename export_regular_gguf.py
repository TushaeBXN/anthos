"""
export_regular_gguf.py — export a regular-model checkpoint to GGUF for llama.cpp and Ollama.

    python export_regular_gguf.py --checkpoint checkpoints/regular-dpo/step_001000.pt --out export/anthos.gguf
    python export_regular_gguf.py --checkpoint ... --out export/anthos.gguf --quant Q4_K_M    # also writes a 4-bit file

The regular model is a llama-style transformer, so it is written as GGUF architecture "llama":

  * Weights map one to one (q/k/v/o, gate/up/down, the two RMSNorms per block, the final norm). The output layer is
    tied to the embedding, which llama.cpp supports by omitting output.weight.
  * Rotary positions: the model rotates interleaved pairs (x0,x1), (x2,x3), ..., which is llama.cpp's native "llama"
    layout, so no q/k permutation is needed (that permutation exists only for Hugging Face checkpoints, which use
    rotate-half).
  * Grouped-query attention groups query heads per key/value head the same way llama.cpp does.
  * Tokenizer: cl100k_base as GPT-2-style byte-level BPE with the "llama-bpe" pre-tokenizer, whose split rule is the
    cl100k rule. Merges are rebuilt from tiktoken's ranks. Ids the tokenizer does not define (100261-100275) and the
    table padding up to vocab_size are named placeholders marked unused.

The checkpoint is verified before loading when it is signed and a key exists. Standard library + torch + tiktoken
only; the GGUF v3 file format is written directly.
"""
from __future__ import annotations

import argparse
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent))
from checkpoint_signing import checked_torch_load, try_load_key
from regular import RegularConfig
from regular.training import EOS_ID, PROMPT_PREFIX, PROMPT_SUFFIX

# ── GGUF v3 writer ───────────────────────────────────────────────────────────
_U8, _I8, _U16, _I16, _U32, _I32, _F32, _BOOL, _STR, _ARR, _U64, _I64, _F64 = range(13)
GGML_F32, GGML_F16 = 0, 1
FILE_TYPE = {"f32": 0, "f16": 1}
ALIGN = 32


def _str(s: str) -> bytes:
    b = s.encode("utf-8")
    return struct.pack("<Q", len(b)) + b


def _value(kind: int, v) -> bytes:
    if kind == _STR:
        return _str(v)
    if kind == _BOOL:
        return struct.pack("<?", bool(v))
    return struct.pack("<" + {_U32: "I", _I32: "i", _F32: "f", _U64: "Q"}[kind], v)


class GGUFWriter:
    def __init__(self):
        self.kv: list[bytes] = []
        self.tensors: list[tuple[str, np.ndarray, int]] = []

    def add(self, key: str, kind: int, value) -> None:
        self.kv.append(_str(key) + struct.pack("<I", kind) + _value(kind, value))

    def add_array(self, key: str, kind: int, values) -> None:
        if kind == _STR:
            body = b"".join(_str(v) for v in values)
        else:
            body = np.asarray(values, dtype={_I32: "<i4", _U32: "<u4", _F32: "<f4"}[kind]).tobytes()
        self.kv.append(_str(key) + struct.pack("<IIQ", _ARR, kind, len(values)) + body)

    def add_tensor(self, name: str, t: torch.Tensor, ggml_type: int) -> None:
        dtype = np.float32 if ggml_type == GGML_F32 else np.float16
        self.tensors.append((name, t.detach().cpu().float().numpy().astype(dtype), ggml_type))

    def write(self, path: Path) -> None:
        infos, offsets, off = [], [], 0
        for name, arr, gtype in self.tensors:
            dims = arr.shape[::-1]                                  # ggml lists the fastest-moving dimension first
            infos.append(_str(name) + struct.pack("<I", len(dims)) + struct.pack(f"<{len(dims)}Q", *dims)
                         + struct.pack("<IQ", gtype, off))
            offsets.append(off)
            off += -(-arr.nbytes // ALIGN) * ALIGN
        header = b"GGUF" + struct.pack("<IQQ", 3, len(self.tensors), len(self.kv)) + b"".join(self.kv) + b"".join(infos)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_name(path.name + ".tmp")
        with open(tmp, "wb") as f:
            f.write(header)
            f.write(b"\0" * (-len(header) % ALIGN))
            for _, arr, _ in self.tensors:
                data = np.ascontiguousarray(arr).tobytes()
                f.write(data)
                f.write(b"\0" * (-len(data) % ALIGN))
        tmp.replace(path)


# ── cl100k tokenizer ─────────────────────────────────────────────────────────

def _bytes_to_unicode() -> dict[int, str]:
    """GPT-2's reversible byte -> printable-character table (what byte-level BPE token strings are written in)."""
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs, n = bs[:], 0
    for b in range(256):
        if b not in bs:
            bs.append(b); cs.append(256 + n); n += 1
    return dict(zip(bs, map(chr, cs)))


def _split(ranks: dict[bytes, int], token: bytes, max_rank: int) -> list[bytes]:
    """Replay BPE on `token` using only merges ranked below max_rank; for a real token this ends in exactly two parts."""
    parts = [bytes([b]) for b in token]
    while True:
        best = None
        for i in range(len(parts) - 1):
            r = ranks.get(parts[i] + parts[i + 1])
            if r is not None and r < max_rank and (best is None or r < best[1]):
                best = (i, r)
        if best is None:
            return parts
        i = best[0]
        parts = parts[:i] + [parts[i] + parts[i + 1]] + parts[i + 2:]


def cl100k_vocab(vocab_size: int) -> tuple[list[str], list[int], list[str]]:
    import tiktoken
    enc = tiktoken.get_encoding("cl100k_base")
    ranks: dict[bytes, int] = enc._mergeable_ranks
    specials: dict[str, int] = enc._special_tokens
    if vocab_size < enc.n_vocab:
        raise ValueError(f"model vocab_size {vocab_size} is smaller than cl100k's {enc.n_vocab} ids")
    b2u = _bytes_to_unicode()
    text = lambda b: "".join(b2u[x] for x in b)

    tokens = [f"<|unused_{i}|>" for i in range(vocab_size)]
    types = [5] * vocab_size                                          # 5 = unused
    for tok, rank in ranks.items():
        tokens[rank], types[rank] = text(tok), 1                      # 1 = normal
    for name, i in specials.items():
        tokens[i], types[i] = name, 3                                 # 3 = control
    merges = []
    for tok, rank in sorted(ranks.items(), key=lambda kv: kv[1]):
        if len(tok) > 1:
            a, b = _split(ranks, tok, rank)
            merges.append(f"{text(a)} {text(b)}")
    return tokens, types, merges


CHAT_TEMPLATE = (                       # the single-turn format SFT and DPO train on
    "{% for message in messages %}"
    "{% if message['role'] == 'user' %}" + PROMPT_PREFIX + "{{ message['content'] }}" + PROMPT_SUFFIX +
    "{% elif message['role'] == 'assistant' %}{{ message['content'] }}<|endoftext|>{% endif %}"
    "{% endfor %}"
)


# ── Export ───────────────────────────────────────────────────────────────────

def export(state: dict, out: Path, dtype: str = "f16", name: str = "anthos-regular") -> Path:
    cfg = RegularConfig(**state["cfg"])
    sd = state["model"]
    w = GGUFWriter()
    w.add("general.architecture", _STR, "llama")
    w.add("general.name", _STR, name)
    w.add("general.file_type", _U32, FILE_TYPE[dtype])
    w.add("llama.vocab_size", _U32, cfg.vocab_size)
    w.add("llama.context_length", _U32, cfg.max_seq_len)
    w.add("llama.embedding_length", _U32, cfg.dim)
    w.add("llama.block_count", _U32, cfg.n_layers)
    w.add("llama.feed_forward_length", _U32, cfg.ffn_dim)
    w.add("llama.attention.head_count", _U32, cfg.n_heads)
    w.add("llama.attention.head_count_kv", _U32, cfg.n_kv_heads)
    w.add("llama.rope.dimension_count", _U32, cfg.head_dim)
    w.add("llama.rope.freq_base", _F32, float(cfg.rope_theta))
    w.add("llama.attention.layer_norm_rms_epsilon", _F32, float(cfg.norm_eps))

    tokens, types, merges = cl100k_vocab(cfg.vocab_size)
    w.add("tokenizer.ggml.model", _STR, "gpt2")
    w.add("tokenizer.ggml.pre", _STR, "llama-bpe")
    w.add_array("tokenizer.ggml.tokens", _STR, tokens)
    w.add_array("tokenizer.ggml.token_type", _I32, types)
    w.add_array("tokenizer.ggml.merges", _STR, merges)
    for k in ("bos", "eos", "padding"):
        w.add(f"tokenizer.ggml.{k}_token_id", _U32, EOS_ID)
    w.add("tokenizer.ggml.add_bos_token", _BOOL, False)       # the model was never trained with a leading token
    w.add("tokenizer.ggml.add_eos_token", _BOOL, False)
    w.add("tokenizer.chat_template", _STR, CHAT_TEMPLATE)

    big = GGML_F32 if dtype == "f32" else GGML_F16
    w.add_tensor("token_embd.weight", sd["embed.weight"], big)
    for i in range(cfg.n_layers):
        p = f"blocks.{i}."
        for src, dst, kind in [("attn_norm.weight", "attn_norm.weight", GGML_F32),
                               ("attn.q.weight", "attn_q.weight", big), ("attn.k.weight", "attn_k.weight", big),
                               ("attn.v.weight", "attn_v.weight", big), ("attn.o.weight", "attn_output.weight", big),
                               ("ffn_norm.weight", "ffn_norm.weight", GGML_F32),
                               ("ffn.gate.weight", "ffn_gate.weight", big), ("ffn.up.weight", "ffn_up.weight", big),
                               ("ffn.down.weight", "ffn_down.weight", big)]:
            w.add_tensor(f"blk.{i}.{dst}", sd[p + src], kind)
    w.add_tensor("output_norm.weight", sd["norm.weight"], GGML_F32)
    expected = {"embed.weight", "norm.weight"} | {f"blocks.{i}.{n}" for i in range(cfg.n_layers) for n in (
        "attn_norm.weight", "attn.q.weight", "attn.k.weight", "attn.v.weight", "attn.o.weight", "ffn_norm.weight",
        "ffn.gate.weight", "ffn.up.weight", "ffn.down.weight")}
    if set(sd) != expected:
        raise ValueError(f"unexpected state-dict keys: {sorted(set(sd) ^ expected)[:5]}")
    w.write(out)
    return out


def quantize(src: Path, quant: str) -> Path:
    tool = shutil.which("llama-quantize")
    if not tool:
        raise SystemExit("llama-quantize not found (install llama.cpp, e.g. brew install llama.cpp)")
    dst = src.with_name(f"{src.stem}-{quant}.gguf")
    subprocess.run([tool, str(src), str(dst), quant], check=True)
    return dst


def main() -> int:
    ap = argparse.ArgumentParser(description="Export a regular-model checkpoint to GGUF")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--out", required=True, help="output .gguf path")
    ap.add_argument("--dtype", choices=sorted(FILE_TYPE), default="f16")
    ap.add_argument("--quant", default=None, help="also write a quantized copy with llama-quantize, e.g. Q4_K_M")
    ap.add_argument("--name", default="anthos-regular")
    ap.add_argument("--require-signed", action="store_true",
                    help="refuse a checkpoint that is unsigned or cannot be verified")
    a = ap.parse_args()

    state = checked_torch_load(a.checkpoint, try_load_key(), a.require_signed, map_location="cpu", weights_only=False)
    out = export(state, Path(a.out), a.dtype, a.name)
    print(f"wrote {out} ({out.stat().st_size / 1e6:,.1f} MB, {a.dtype})")
    if a.quant:
        q = quantize(out, a.quant)
        print(f"wrote {q} ({q.stat().st_size / 1e6:,.1f} MB, {a.quant})")
    return 0


if __name__ == "__main__":
    sys.exit(main())

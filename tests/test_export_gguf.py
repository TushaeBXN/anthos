"""
GGUF export of the regular model.

Always: the file is valid GGUF v3 with the llama tensor layout and a complete cl100k tokenizer.
With llama.cpp installed: llama.cpp tokenizes exactly like tiktoken, and a model trained on a copy task (which only
works if attention, rotary positions and grouped KV heads are all wired right) generates the same tokens in
llama.cpp as in PyTorch, in both f32 and f16.
"""

import ast
import dataclasses
import random
import shutil
import struct
import subprocess
import sys
from pathlib import Path

import pytest
import tiktoken
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import export_regular_gguf as E
import generate_regular as G
from regular import Regular, RegularConfig

ENC = tiktoken.get_encoding("cl100k_base")
CFG = RegularConfig(vocab_size=100352, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=128)
HAVE_LLAMA = all(shutil.which(t) for t in ("llama-tokenize", "llama-simple"))
needs_llama = pytest.mark.skipif(not HAVE_LLAMA, reason="needs llama.cpp (llama-tokenize, llama-simple)")


def _state(model, cfg=CFG):
    return {"model": model.state_dict(), "cfg": dataclasses.asdict(cfg)}


def _read_gguf(path: Path) -> tuple[dict, dict]:
    """Minimal GGUF v3 reader: (metadata, {tensor name: (dims, ggml type)})."""
    f = open(path, "rb")
    rd = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    s = lambda: f.read(rd("Q")[0]).decode("utf-8")
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
    def value(kind):
        if kind == 8:
            return s()
        if kind == 9:
            sub, n = rd("IQ")
            return [value(sub) for _ in range(n)]
        return rd(scalar[kind])[0]
    assert f.read(4) == b"GGUF"
    version, n_t, n_kv = rd("IQQ")
    assert version == 3
    meta = {}
    for _ in range(n_kv):
        k = s()
        meta[k] = value(rd("I")[0])
    tensors = {}
    for _ in range(n_t):
        name = s()
        dims = rd(f"{rd('I')[0]}Q")
        gtype, _off = rd("IQ")
        tensors[name] = (dims, gtype)
    return meta, tensors


@pytest.fixture(scope="module")
def tiny_gguf(tmp_path_factory):
    torch.manual_seed(0)
    path = tmp_path_factory.mktemp("gguf") / "tiny.gguf"
    E.export(_state(Regular(CFG)), path, "f16")
    return path


def test_file_layout(tiny_gguf):
    meta, tensors = _read_gguf(tiny_gguf)
    assert meta["general.architecture"] == "llama"
    assert (meta["llama.block_count"], meta["llama.embedding_length"], meta["llama.attention.head_count"],
            meta["llama.attention.head_count_kv"], meta["llama.feed_forward_length"]) == (2, 64, 4, 2, 128)
    assert meta["llama.rope.freq_base"] == CFG.rope_theta and meta["llama.rope.dimension_count"] == 16
    assert tensors["token_embd.weight"] == ((64, 100352), E.GGML_F16)       # ggml lists the row length first
    assert tensors["blk.1.attn_k.weight"] == ((64, 32), E.GGML_F16)          # 2 KV heads x 16
    assert tensors["blk.0.attn_norm.weight"][1] == E.GGML_F32
    assert "output.weight" not in tensors                                     # tied to the embedding
    assert len(tensors) == 2 + 9 * CFG.n_layers


def test_tokenizer_section(tiny_gguf):
    meta, _ = _read_gguf(tiny_gguf)
    tokens, types = meta["tokenizer.ggml.tokens"], meta["tokenizer.ggml.token_type"]
    assert len(tokens) == len(types) == 100352
    assert tokens[100257] == "<|endoftext|>" and types[100257] == 3
    assert types[100265] == 5 and types[100351] == 5                          # undefined id and table padding
    assert tokens[ENC.encode_ordinary(" the")[0]] == "Ġthe"                   # byte-level BPE spelling
    assert len(meta["tokenizer.ggml.merges"]) == sum(len(t) > 1 for t in ENC._mergeable_ranks)
    assert meta["tokenizer.ggml.eos_token_id"] == 100257 and meta["tokenizer.ggml.add_bos_token"] is False
    assert "### Instruction:" in meta["tokenizer.chat_template"]


def test_refuses_a_vocab_smaller_than_cl100k(tmp_path):
    small = dataclasses.replace(CFG, vocab_size=1024)
    with pytest.raises(ValueError, match="smaller than cl100k"):
        E.export(_state(Regular(small), small), tmp_path / "x.gguf")


@needs_llama
def test_llama_cpp_tokenizes_like_tiktoken(tiny_gguf):
    for text in ["Hello world!", "### Instruction:\nName a river.\n\n### Response:\n",
                 "def f(x):\n    return x**2  # café 東京", "I'm here, you'll see;   spaces\n\n\n",
                 "emoji 🚀 and tabs\tdone", "don't DON'T It's 12345"]:
        r = subprocess.run(["llama-tokenize", "-m", str(tiny_gguf), "-p", text, "--ids", "--no-bos", "--log-disable"],
                           capture_output=True, text=True, timeout=120)
        ids = ast.literal_eval([l for l in r.stdout.splitlines() if l.startswith("[")][-1])
        assert ids == ENC.encode_ordinary(text), text


@needs_llama
@pytest.mark.parametrize("dtype", ["f32", "f16"])
def test_llama_cpp_generates_what_pytorch_generates(copy_model, tmp_path, dtype):
    model, prompt_ids, expected = copy_model
    torch_ids = G.generate(model, prompt_ids, len(expected), 0.0, 0, torch.device("cpu"))[len(prompt_ids):]
    assert torch_ids == expected                                              # the model really learned to copy
    path = tmp_path / f"copy-{dtype}.gguf"
    E.export(_state(model), path, dtype)
    prompt = ENC.decode(prompt_ids)
    r = subprocess.run(["llama-simple", "-m", str(path), "-n", str(len(expected)), prompt],
                       capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr[-1500:]
    assert r.stdout.startswith(prompt)
    assert r.stdout[len(prompt):].rstrip("\n") == ENC.decode(expected)


@pytest.fixture(scope="module")
def copy_model():
    """Tiny model trained to repeat a random 10-letter sequence: needs attention to reach exactly 10 tokens back."""
    letters = [ENC.encode_ordinary(" " + c)[0] for c in "abcdefghijklmnopqrstuvwxyz"]
    rng = random.Random(0)
    torch.manual_seed(0)
    model = Regular(CFG)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-3, weight_decay=0)
    n = 10
    for _ in range(250):
        seqs = [rng.choices(letters, k=n) for _ in range(32)]
        x = torch.tensor([s + s + s[:3] for s in seqs])
        loss = F.cross_entropy(model(x[:, :-1])[:, n:].flatten(0, 1), x[:, n + 1:].flatten())
        opt.zero_grad(); loss.backward(); opt.step()
    model.eval()
    seq = random.Random(123).choices(letters, k=n)
    return model, seq + seq[:2], seq[2:]

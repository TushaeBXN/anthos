"""Generation: greedy mode, never sampling padding ids, decoding only the reply, and verified checkpoint loads."""

import dataclasses
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tiktoken
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import checkpoint_signing as S
import generate_regular as G
from regular import Regular, RegularConfig
from regular.training import format_prompt, save_checkpoint

CFG = RegularConfig(vocab_size=100352, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=128)
TOK = tiktoken.get_encoding("cl100k_base")
CPU = torch.device("cpu")


def _model():
    torch.manual_seed(0)
    return Regular(CFG).eval()


class Rigged(torch.nn.Module):
    """Always puts the most weight on `best`, then on `second`."""
    def __init__(self, best, second):
        super().__init__()
        self.cfg, self.best, self.second = CFG, best, second

    def forward(self, ids):
        out = torch.zeros(ids.shape[0], ids.shape[1], CFG.vocab_size)
        out[..., self.best], out[..., self.second] = 50.0, 40.0
        return out


def test_temperature_zero_is_greedy_and_does_not_crash():
    m, prompt = _model(), TOK.encode_ordinary("The river")
    a = G.generate(m, prompt, 6, 0.0, 50, CPU)
    b = G.generate(m, prompt, 6, 0.0, 50, CPU)
    assert a == b and len(a) > len(prompt)                          # deterministic (it used to divide by zero)
    with torch.no_grad():
        assert a[len(prompt)] == int(m(torch.tensor([prompt]))[0, -1, :G.TOKENIZER_VOCAB].argmax())


def test_padding_ids_are_never_produced():
    out = G.generate(Rigged(best=100300, second=42), [1, 2, 3], 5, 1.0, 50, CPU)
    assert out[3:] == [42] * 5                                      # 100300 is padding: masked out


def test_stops_after_end_of_text():
    out = G.generate(Rigged(best=100257, second=42), [1, 2], 10, 0.0, 0, CPU)
    assert out == [1, 2, 100257]


def test_reply_is_decoded_from_new_ids_only():
    """The old code searched the decoded text for "### Response:", so a prompt containing it was split wrongly."""
    prompt = TOK.encode_ordinary(format_prompt("Explain the marker ### Response:\n in this format."))
    reply = TOK.encode_ordinary("It starts the answer.") + [100257]
    assert G.completion_text(TOK, prompt, prompt + reply) == "It starts the answer."


@pytest.fixture
def ckpt(tmp_path, monkeypatch):
    key = S.generate_key(tmp_path / "k.key")
    monkeypatch.setenv("ANTHOS_SIGNING_KEY", str(key))
    (tmp_path / "run").mkdir()
    return save_checkpoint(tmp_path / "run", 7, {"model": _model().state_dict(), "step": 7,
                                                 "cfg": dataclasses.asdict(CFG)}, S.load_key(key))


def test_signed_checkpoint_loads_and_tampered_one_is_refused(ckpt):
    model, cfg = G.load_model(str(ckpt), CPU)
    assert cfg == CFG
    ckpt.write_bytes(ckpt.read_bytes() + b"x")
    with pytest.raises(S.CheckpointVerificationError):
        G.load_model(str(ckpt), CPU)


def test_require_signed_refuses_an_unsigned_checkpoint(ckpt):
    S.manifest_path(ckpt).unlink()
    G.load_model(str(ckpt), CPU)                                    # default: warns and loads
    with pytest.raises(S.CheckpointVerificationError):
        G.load_model(str(ckpt), CPU, require_signed=True)


def test_cli_instruct_greedy(ckpt, tmp_path):
    r = subprocess.run([sys.executable, str(ROOT / "generate_regular.py"), "--checkpoint", str(ckpt), "--instruct",
                        "--temperature", "0", "--max-new", "5", "--device", "cpu", "--prompt", "Name a river."],
                       cwd=tmp_path, env=dict(os.environ, PYTHONPATH=str(ROOT)), capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr[-2000:]
    assert "### Instruction" not in r.stdout                        # only the reply is printed

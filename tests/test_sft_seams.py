"""SFT seams: it loads, saves and signs checkpoints like pretraining, and never hangs on data that does not fit."""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import checkpoint_signing as S
from regular import Regular, RegularConfig
from regular.training import format_prompt, save_checkpoint

CFG = RegularConfig(vocab_size=100352, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=128)


@pytest.fixture
def work(tmp_path):
    key = S.generate_key(tmp_path / "k.key")
    torch.manual_seed(0)
    model = Regular(CFG)
    (tmp_path / "pre").mkdir()
    pre = save_checkpoint(tmp_path / "pre", 10, {"model": model.state_dict(), "step": 10,
                                                 "cfg": dataclasses.asdict(CFG)}, S.load_key(key))
    (tmp_path / "short.jsonl").write_text("\n".join(json.dumps({"instruction": f"Say {i}.", "response": f"{i}."})
                                                    for i in range(40)))
    (tmp_path / "long.jsonl").write_text("\n".join(json.dumps({"instruction": "word " * 300, "response": "ok"})
                                                   for _ in range(40)))
    env = dict(os.environ, ANTHOS_SIGNING_KEY=str(key), PYTHONPATH=str(ROOT))
    return tmp_path, pre, env


def _sft(work, *args, data="short.jsonl", timeout=300):
    tmp, pre, env = work
    return subprocess.run([sys.executable, str(ROOT / "train_regular_sft.py"), "--init-from", str(pre),
                           "--datasets", "local", "--local-data", data, "--seq-len", "64", "--batch-size", "2",
                           "--grad-accum", "1", "--warmup", "1", "--log-every", "1", "--device", "cpu", *args],
                          cwd=tmp, env=env, capture_output=True, text=True, timeout=timeout)


def test_saves_are_signed_and_pruned(work):
    r = _sft(work, "--steps", "3", "--save-every", "1")
    assert r.returncode == 0, r.stderr[-2000:]
    run = work[0] / "checkpoints/regular-sft"
    assert sorted(p.name for p in run.glob("step_*")) == ["step_000003.pt", "step_000003.pt.sig.json"]
    assert S.verify_checkpoint(run / "step_000003.pt", S.load_key(work[0] / "k.key")) == (True, "valid")
    assert "40/40 sampled examples fit" in r.stdout


def test_tampered_starting_checkpoint_is_refused(work):
    pre = work[1]
    pre.write_bytes(pre.read_bytes() + b"x")
    r = _sft(work, "--steps", "1")
    assert r.returncode != 0 and "CheckpointVerificationError" in r.stderr
    assert not list((work[0] / "checkpoints/regular-sft").glob("step_*.pt"))        # nothing was trained or saved


def test_data_that_never_fits_stops_instead_of_hanging(work):
    r = _sft(work, "--steps", "1", data="long.jsonl", timeout=120)     # the old loader looped forever here
    assert r.returncode != 0
    assert "0/40 sampled examples fit" in r.stdout
    assert "only 0 of 40 examples fit in --seq-len 64" in r.stderr


def test_seq_len_longer_than_the_model_is_refused(work):
    r = _sft(work, "--steps", "1", "--seq-len", "512")
    assert r.returncode != 0 and "longer than the checkpoint's max_seq_len 128" in r.stderr


def test_shared_prompt_format_is_what_sft_trains_on():
    import tiktoken
    import train_regular_sft as T
    tok = tiktoken.get_encoding("cl100k_base")
    x, y = T.tokenize(tok, "Name a river.", "The Nile.", 64)
    prompt = tok.encode_ordinary(format_prompt("Name a river."))
    assert x[:len(prompt)].tolist() == prompt
    learned = [t for t in y.tolist() if t != -100]
    assert learned == tok.encode_ordinary("The Nile.") + [100257]

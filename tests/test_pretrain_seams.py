"""Pretraining seams: streamed runs get a real held-out split, and data from the wrong tokenizer is refused."""

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import train_regular as TR
from anthos.data import PackedTextDataset, get_dataloader, is_heldout_doc
from regular import PRESETS, RegularConfig

DOCS = [{"text": f"document {i} " + "words about rivers and hills " * (5 + i % 7)} for i in range(2000)]


class FakeStream(list):
    """Stands in for a streamed Hugging Face dataset (FineWeb-Edu has only a train split)."""
    def shuffle(self, seed, buffer_size):
        import random
        out = FakeStream(self)
        random.Random(seed).shuffle(out)
        return out


@pytest.fixture
def fake_hf(monkeypatch):
    import datasets
    def load_dataset(name, *args, split="train", streaming=False, **kw):
        if split != "train":
            raise ValueError(f"Bad split: {split}. Available splits: ['train']")
        return FakeStream(DOCS)
    monkeypatch.setattr(datasets, "load_dataset", load_dataset)


def _docs_in(ds) -> set:
    eos, seen, buf = ds.eos, set(), []
    for chunk in ds:
        buf.extend(chunk.tolist())
        if len(buf) > 200_000:
            break
    text = ds.tok.decode([t for t in buf if t != eos])
    return {int(w) for w in text.split("document ")[1:] for w in [w.split()[0]] if w.isdigit()}


def test_heldout_choice_is_stable_and_about_the_right_size():
    texts = [d["text"] for d in DOCS]
    picks = [is_heldout_doc(t, 0.1) for t in texts]
    assert picks == [is_heldout_doc(t, 0.1) for t in texts]        # same answer every time
    assert 0.05 < sum(picks) / len(picks) < 0.15


def test_train_and_heldout_streams_never_share_a_document(fake_hf):
    train = _docs_in(PackedTextDataset("fake", "train", 64, heldout_frac=0.1, shuffle_seed=3))
    held = _docs_in(PackedTextDataset("fake", "train", 64, heldout_frac=0.1, heldout=True))
    assert train and held and not (train & held)
    assert all(is_heldout_doc(DOCS[i]["text"], 0.1) for i in held)


def test_heldout_needs_a_fraction():
    with pytest.raises(ValueError):
        PackedTextDataset("fake", "train", 64, heldout=True)


def test_streaming_run_reports_heldout_loss(fake_hf, tmp_path, monkeypatch, capsys):
    """The bug: streaming asked for a "validation" split, got an error, and never evaluated again."""
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("ANTHOS_SIGNING_KEY", str(tmp_path / "none.key"))
    monkeypatch.setattr(sys, "argv", ["train_regular.py", "--preset", "tiny", "--vocab-size", "100352", "--streaming",
                                      "--hf-dataset", "fake", "--heldout-frac", "0.1", "--seq-len", "32",
                                      "--batch-size", "2", "--grad-accum", "1", "--steps", "4", "--eval-every", "2",
                                      "--save-every", "100", "--log-every", "100", "--warmup", "1", "--device", "cpu"])
    TR.main()
    evals = [json.loads(l.split("EVAL ", 1)[1]) for l in capsys.readouterr().out.splitlines()
             if l.startswith("EVAL {")]
    assert [e["step"] for e in evals] == [2, 4]
    assert all(e["val_loss"] > 0 for e in evals)


def _args(**kw):
    return SimpleNamespace(**{"streaming": False, "data": "", **kw})


def _shards(tmp_path, **meta):
    (tmp_path / "meta.json").write_text(json.dumps(meta))
    return str(tmp_path)


def test_tokenizer_guard(tmp_path):
    big = PRESETS["138m"]
    TR.check_data_tokenizer(_args(data=_shards(tmp_path, eos=100257, vocab_size=100277)), big)   # cl100k: fine
    TR.check_data_tokenizer(_args(streaming=True), big)
    with pytest.raises(SystemExit, match="end-of-text id 50256"):                                   # old GPT-2-style
        TR.check_data_tokenizer(_args(data=_shards(tmp_path, eos=50256, vocab_size=50262)), big)
    with pytest.raises(SystemExit, match="more than the model's vocab_size 1024"):                  # docstring smoke test bug
        TR.check_data_tokenizer(_args(streaming=True), PRESETS["tiny"])
    with pytest.raises(SystemExit, match="missing"):
        TR.check_data_tokenizer(_args(data=str(tmp_path / "nowhere")), big)


def test_shard_builder_defaults_to_cl100k(tmp_path):
    (tmp_path / "docs.jsonl").write_text("\n".join(json.dumps(d) for d in DOCS[:300]))
    subprocess.run([sys.executable, str(ROOT / "scripts/data/make_pretrain_data.py"), "--local-jsonl", "docs.jsonl",
                    "--tokens", "5000", "--val-tokens", "500", "--shard-tokens", "5000", "--out", "pt"],
                   cwd=tmp_path, check=True, capture_output=True)
    meta = json.loads((tmp_path / "pt/meta.json").read_text())
    assert meta["tokenizer"] == "tiktoken:cl100k_base" and meta["eos"] == 100257

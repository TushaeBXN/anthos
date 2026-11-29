"""
End-to-end simulation of the regular-model pipeline on a tiny model, on CPU, in about a minute.

Every stage consumes the REAL output of the stage before it:

    documents.jsonl -> make_pretrain_data.py -> shards + meta.json
                    -> train_regular.py      -> signed pretraining checkpoint
                    -> train_regular_sft.py  -> SFT checkpoint
                    -> train_regular_dpo.py  -> DPO checkpoint
                    -> generate_regular.py   -> instruction-format text

Each stage runs through its own command-line entry point. The checks are about the joins: files exist and load, the model config survives
every hop unchanged, every stage uses the same tokenizer, losses are finite, signing holds.
"""

import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import tiktoken
import torch

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import checkpoint_signing as S
from regular import Regular, RegularConfig

ENC = tiktoken.get_encoding("cl100k_base")
VOCAB = 100352            # cl100k (100,277 ids) padded, as in RegularConfig
SEQ = 64
TINY = ["--preset", "tiny", "--vocab-size", str(VOCAB), "--seq-len", str(SEQ), "--device", "cpu"]

WORDS = ("the model reads a page and learns how words follow one another in plain english text about "
         "rivers mountains cities numbers music history code tools and people").split()


def _run(script: str, *args: str, cwd: Path, env: dict) -> str:
    r = subprocess.run([sys.executable, str(ROOT / script), *args], cwd=cwd, env=env,
                       capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"{script} failed:\n{r.stdout[-3000:]}\n{r.stderr[-3000:]}"
    return r.stdout


def _load(path: Path) -> dict:
    return torch.load(path, map_location="cpu", weights_only=False)


@pytest.fixture(scope="module")
def pipeline(tmp_path_factory):
    import os
    work = tmp_path_factory.mktemp("pipeline")
    env = dict(os.environ, ANTHOS_SIGNING_KEY=str(work / "signing.key"), PYTHONPATH=str(ROOT))
    S.generate_key(work / "signing.key")
    out = {"work": work, "env": env}

    # ── Stage 1: documents -> pretraining shards ─────────────────────────────
    gen = torch.Generator().manual_seed(0)
    docs = [" ".join(WORDS[i] for i in torch.randint(0, len(WORDS), (60,), generator=gen).tolist()) for _ in range(400)]
    (work / "docs.jsonl").write_text("\n".join(json.dumps({"text": d}) for d in docs))
    _run("scripts/data/make_pretrain_data.py", "--local-jsonl", "docs.jsonl",      # default tokenizer on purpose
         "--tokens", "20000", "--val-tokens", "3000", "--shard-tokens", "10000", "--out", "data/pt", cwd=work, env=env)
    out["meta"] = json.loads((work / "data/pt/meta.json").read_text())

    # ── Stage 2: shards -> pretraining checkpoint ────────────────────────────
    out["pre_log"] = _run("train_regular.py", *TINY, "--data", "data/pt", "--run-name", "pre", "--steps", "4",
                          "--batch-size", "2", "--grad-accum", "2", "--save-every", "2", "--eval-every", "2",
                          "--log-every", "1", "--warmup", "2", cwd=work, env=env)
    out["pre_ckpt"] = work / "checkpoints/pre/step_000004.pt"

    # ── Stage 3: pretraining checkpoint -> SFT checkpoint ────────────────────
    sft = [{"instruction": f"Name a word about {w}.", "response": f"A good word is {w}."} for w in WORDS]
    (work / "sft.jsonl").write_text("\n".join(json.dumps(e) for e in sft))
    out["sft_log"] = _run("train_regular_sft.py", "--init-from", str(out["pre_ckpt"]), "--run-name", "sft",
                          "--datasets", "local", "--local-data", "sft.jsonl", "--steps", "2", "--batch-size", "2",
                          "--grad-accum", "1", "--seq-len", str(SEQ), "--save-every", "2", "--log-every", "1",
                          "--warmup", "1", "--device", "cpu", cwd=work, env=env)
    out["sft_ckpt"] = work / "checkpoints/sft/step_000002.pt"

    # ── Stage 4: SFT checkpoint -> DPO checkpoint ────────────────────────────
    pairs = [{"prompt": f"Name a word about {w}.", "chosen": f"A good word is {w}.", "rejected": "I cannot help with that."}
             for w in WORDS]
    (work / "dpo.jsonl").write_text("\n".join(json.dumps(p) for p in pairs))
    _run("train_regular_dpo.py", "--init-from", str(out["sft_ckpt"]), "--run-name", "dpo", "--datasets", "local",
         "--local-data", "dpo.jsonl", "--steps", "2", "--batch-size", "2", "--grad-accum", "1", "--seq-len", str(SEQ),
         "--save-every", "2", "--log-every", "1", "--warmup", "1", "--device", "cpu", cwd=work, env=env)
    out["dpo_ckpt"] = work / "checkpoints/dpo/step_000002.pt"
    out["dpo_log"] = (work / "checkpoints/dpo/train.log").read_text()
    return out


def _records(log: str) -> list[dict]:
    return [json.loads(l.split(" ", 1)[1] if l.startswith("EVAL ") else l)
            for l in log.splitlines() if l.lstrip("EVAL ").startswith("{")]


def test_shards_use_the_tokenizer_every_later_stage_uses(pipeline):
    m = pipeline["meta"]
    assert m["eos"] == ENC.eot_token == 100257               # SFT, DPO and generation all hard-code 100257
    assert m["vocab_size"] == ENC.n_vocab <= VOCAB
    assert m["dtype"] == "uint32"                           # cl100k does not fit uint16


def test_pretraining_trains_evaluates_and_signs(pipeline):
    recs = _records(pipeline["pre_log"])
    losses = [r["loss"] for r in recs if "loss" in r]
    assert len(losses) == 4 and all(math.isfinite(l) for l in losses)
    assert abs(losses[0] - math.log(VOCAB)) < 1.0            # an untrained model starts near uniform
    assert any("heldout_ce" in r and math.isfinite(r["heldout_ce"]) for r in recs)
    assert S.verify_checkpoint(pipeline["pre_ckpt"], S.load_key(pipeline["work"] / "signing.key")) == (True, "valid")


def test_config_survives_every_hop(pipeline):
    cfgs = [_load(pipeline[k])["cfg"] for k in ("pre_ckpt", "sft_ckpt", "dpo_ckpt")]
    assert cfgs[0] == cfgs[1] == cfgs[2]
    assert cfgs[0]["vocab_size"] == VOCAB


def test_each_stage_starts_from_the_previous_stages_weights(pipeline):
    pre, sft, dpo = (_load(pipeline[k])["model"] for k in ("pre_ckpt", "sft_ckpt", "dpo_ckpt"))
    for name in pre:
        assert pre[name].shape == sft[name].shape == dpo[name].shape
    moved = lambda a, b: max((a[n] - b[n]).abs().max().item() for n in a)
    assert 0 < moved(pre, sft) < 1.0          # SFT changed the weights, a little
    assert 0 < moved(sft, dpo) < 1.0          # so did DPO


def test_sft_and_dpo_losses_are_sane(pipeline):
    sft = [r["loss"] for r in _records(pipeline["sft_log"]) if "loss" in r]
    assert sft and all(math.isfinite(l) for l in sft)
    dpo = [r for r in _records(pipeline["dpo_log"]) if "loss" in r]
    assert dpo and all(math.isfinite(r["loss"]) for r in dpo)
    assert abs(dpo[0]["loss"] - math.log(2)) < 0.05          # policy == reference at the start: loss = ln 2


def test_generation_reads_the_final_checkpoint_in_the_training_format(pipeline):
    import generate_regular as G
    model, cfg = G.load_model(str(pipeline["dpo_ckpt"]), torch.device("cpu"))
    assert cfg == RegularConfig(**_load(pipeline["dpo_ckpt"])["cfg"])
    prompt = ENC.encode_ordinary("### Instruction:\nName a word about rivers.\n\n### Response:\n")
    torch.manual_seed(0)
    out = G.generate(model, prompt, max_new=8, temperature=1.0, top_k=50, device=torch.device("cpu"))
    assert out[:len(prompt)] == prompt and len(out) > len(prompt)
    assert all(0 <= t < VOCAB for t in out)


def test_every_stage_signs_its_checkpoint(pipeline):
    key = S.load_key(pipeline["work"] / "signing.key")
    for k in ("pre_ckpt", "sft_ckpt", "dpo_ckpt"):
        assert S.verify_checkpoint(pipeline[k], key) == (True, "valid"), k

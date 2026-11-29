"""DPO: the maths matches the DPO definition, the policy actually learns, and it loads/saves like the other stages."""

import dataclasses
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest
import tiktoken
import torch
import torch.nn.functional as F

ROOT = Path(__file__).parent.parent
sys.path.insert(0, str(ROOT))

import checkpoint_signing as S
import train_regular_dpo as D
from regular import Regular, RegularConfig
from regular.training import save_checkpoint

CFG = RegularConfig(vocab_size=100352, dim=64, n_layers=2, n_heads=4, n_kv_heads=2, ffn_dim=128, max_seq_len=128)
TOK = tiktoken.get_encoding("cl100k_base")


def _reference_logps(logits, labels):
    """Brute force in float64: sum over response tokens of log softmax(logits)[target]."""
    lp = F.log_softmax(logits.double(), -1)
    out = []
    for b in range(labels.shape[0]):
        out.append(sum(lp[b, t, labels[b, t]].item() for t in range(labels.shape[1]) if labels[b, t] != -100))
    return torch.tensor(out, dtype=torch.float64)


def _labels(B=3, T=12, V=50, seed=0):
    g = torch.Generator().manual_seed(seed)
    logits = torch.randn(B, T, V, generator=g) * 2
    labels = torch.randint(0, V, (B, T), generator=g)
    labels[0, :4] = -100; labels[1, 8:] = -100; labels[2, ::2] = -100     # prompt / padding masks of varied shape
    return logits, labels


def test_logps_are_the_sum_over_response_tokens():
    logits, labels = _labels()
    got = D.compute_logps(logits, labels)
    assert torch.allclose(got.double(), _reference_logps(logits, labels), atol=1e-4)


def test_length_norm_is_the_per_token_mean():
    logits, labels = _labels()
    n = (labels != -100).sum(-1).double()
    got = D.compute_logps(logits, labels, length_norm=True)
    assert torch.allclose(got.double(), _reference_logps(logits, labels) / n, atol=1e-4)


def test_bf16_logits_are_scored_in_float32():
    """The old code took log_softmax in bf16 (~0.025 nats error per token at 100K vocab)."""
    logits, labels = _labels(V=100352, T=16)
    lb = logits.bfloat16()
    got = D.compute_logps(lb, labels)
    assert got.dtype == torch.float32
    assert torch.allclose(got.double(), _reference_logps(lb.float(), labels), atol=1e-3)


def test_dpo_loss_starts_at_ln2_and_rewards_the_margin():
    lp = torch.tensor([-10.0, -12.0])
    loss, cr, rr, acc = D.dpo_loss(lp[:1], lp[1:], lp[:1], lp[1:], beta=0.1)
    assert abs(loss.item() - torch.log(torch.tensor(2.0)).item()) < 1e-6         # policy == reference
    loss2, *_ = D.dpo_loss(lp[:1] + 1.0, lp[1:] - 1.0, lp[:1], lp[1:], beta=0.1)  # policy prefers chosen more
    assert loss2.item() < loss.item()


def test_policy_learns_to_prefer_the_chosen_answer():
    torch.manual_seed(0)
    policy, ref = Regular(CFG), Regular(CFG)
    ref.load_state_dict(policy.state_dict()); ref.eval()
    pairs = [(f"Name {w}.", f"The {w} is here.", "I refuse.") for w in ("river", "hill", "lake", "road")]
    xc, yc, xr, yr = (torch.stack(t) for t in zip(*[D.tokenize_pair(TOK, *p, 32) for p in pairs]))
    x, y = torch.cat([xc, xr]), torch.cat([yc, yr])
    with torch.no_grad():
        r_c, r_r = D.compute_logps(ref(x), y).chunk(2)
    opt = torch.optim.AdamW(policy.parameters(), lr=1e-3)
    margins = []
    for _ in range(15):
        p_c, p_r = D.compute_logps(policy(x), y).chunk(2)
        loss, cr, rr, acc = D.dpo_loss(p_c, p_r, r_c, r_r, beta=0.1)
        opt.zero_grad(); loss.backward(); opt.step()
        margins.append(cr - rr)
    assert margins[-1] > margins[0] + 0.5 and acc == 1.0


def test_local_pairs_in_the_generator_format(tmp_path):
    f = tmp_path / "pairs.jsonl"
    f.write_text("\n".join([json.dumps({"prompt": "Q1", "chosen": "good", "rejected": "bad"}),
                            json.dumps({"instruction": "Q2", "chosen": "fine", "rejected": "poor"}),
                            json.dumps({"prompt": "Q3", "chosen": "same", "rejected": "same"})]))   # dropped
    assert sorted(D.load_examples(["local"], local_data=[str(f)])) == [("Q1", "good", "bad"), ("Q2", "fine", "poor")]
    with pytest.raises(ValueError):
        D.load_examples(["local"])


@pytest.fixture
def work(tmp_path):
    key = S.generate_key(tmp_path / "k.key")
    torch.manual_seed(0)
    (tmp_path / "sft").mkdir()
    sft = save_checkpoint(tmp_path / "sft", 5, {"model": Regular(CFG).state_dict(), "step": 5,
                                                "cfg": dataclasses.asdict(CFG)}, S.load_key(key))
    (tmp_path / "pairs.jsonl").write_text("\n".join(
        json.dumps({"prompt": f"Say {i}.", "chosen": f"{i}.", "rejected": "No."}) for i in range(20)))
    env = dict(os.environ, ANTHOS_SIGNING_KEY=str(key), PYTHONPATH=str(ROOT))
    return tmp_path, sft, env


def _dpo(work, *args):
    tmp, sft, env = work
    return subprocess.run([sys.executable, str(ROOT / "train_regular_dpo.py"), "--init-from", str(sft),
                           "--datasets", "local", "--local-data", "pairs.jsonl", "--seq-len", "32",
                           "--batch-size", "2", "--grad-accum", "1", "--warmup", "1", "--log-every", "1",
                           "--device", "cpu", *args], cwd=tmp, env=env, capture_output=True, text=True, timeout=300)


def test_cli_saves_signed_pruned_checkpoints(work):
    r = _dpo(work, "--steps", "3", "--save-every", "1")
    assert r.returncode == 0, r.stderr[-2000:]
    run = work[0] / "checkpoints/regular-dpo"
    assert sorted(p.name for p in run.glob("step_*")) == ["step_000003.pt", "step_000003.pt.sig.json"]
    assert "20/20 sampled pairs fit" in r.stdout


def test_cli_refuses_a_tampered_reference(work):
    work[1].write_bytes(work[1].read_bytes() + b"x")
    r = _dpo(work, "--steps", "1")
    assert r.returncode != 0 and "CheckpointVerificationError" in r.stderr

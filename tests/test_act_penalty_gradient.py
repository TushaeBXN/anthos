"""
ACT ponder penalty gradients.

act_penalty="count" (default, legacy): `act_aux = loops_used.mean()`, a count
built from boolean still_running flags. It adds a number to the loss but sends
NO gradient to the halting head, so act_aux_coef cannot teach the model to stop
looping earlier. Kept as the default so every trained checkpoint and resumed
run behaves as before.

act_penalty="ponder": Graves' ponder cost N + R, where R is the remainder
(1 - sum of halting probabilities before the halting step, or 1 - sum p for a
token that never halts). R is differentiable, and minimising it raises earlier
halting probabilities, so tokens stop sooner.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from anthos.main import Anthos, AnthosConfig

T = 8
MODES = ["standard", "remainder"]


def _model(act_mode: str, act_aux_coef: float, act_penalty: str = "count") -> Anthos:
    cfg = AnthosConfig(
        vocab_size=100, dim=64, n_heads=4, n_kv_heads=2, max_seq_len=64,
        max_loop_iters=4, prelude_layers=1, coda_layers=1, n_thought_tokens=4,
        attn_type="gqa", n_experts=4, n_shared_experts=1, n_experts_per_tok=2,
        expert_dim=32, act_mode=act_mode, act_penalty=act_penalty,
        # isolate the ACT penalty: every other auxiliary term off
        act_aux_coef=act_aux_coef, moe_aux_coef=0.0,
        prerouter_loss_coef=0.0, zloss_coef=0.0,
    )
    torch.manual_seed(0)
    return Anthos(cfg).train()


def _ids() -> torch.Tensor:
    torch.manual_seed(1)
    return torch.randint(0, 100, (2, T))


def _halt_grad(m: Anthos) -> torch.Tensor | None:
    return m.recurrent.act.halt.weight.grad


@pytest.mark.parametrize("act_mode", MODES)
def test_count_penalty_sends_no_gradient_to_halting_head(act_mode):
    """Legacy default: the penalty is in the loss but cannot move the halting head."""
    m = _model(act_mode, act_aux_coef=1.0, act_penalty="count")
    _, aux = m(_ids(), n_loops=4, return_aux=True)
    assert aux.sum().item() > 0
    if aux.requires_grad:
        aux.sum().backward()
    g = _halt_grad(m)
    assert g is None or g.abs().sum().item() == 0.0


@pytest.mark.parametrize("act_mode", MODES)
def test_ponder_penalty_trains_halting_head(act_mode):
    m = _model(act_mode, act_aux_coef=1.0, act_penalty="ponder")
    _, aux = m(_ids(), n_loops=4, return_aux=True)
    aux.sum().backward()
    g = _halt_grad(m)
    assert g is not None and g.abs().sum().item() > 0


@pytest.mark.parametrize("act_mode", MODES)
def test_ponder_penalty_pushes_toward_halting_sooner(act_mode):
    """One step down the ponder gradient raises the first-loop halting probability."""
    m = _model(act_mode, act_aux_coef=1.0, act_penalty="ponder")
    ids = _ids()
    halt = m.recurrent.act.halt
    opt = torch.optim.SGD(halt.parameters(), lr=1.0)

    _, aux = m(ids, n_loops=4, return_aux=True)
    p0_before = m.halt_probs[..., 0].mean().item()
    opt.zero_grad()
    aux.sum().backward()
    opt.step()

    with torch.no_grad():
        m(ids, n_loops=4, return_aux=True)
    assert m.halt_probs[..., 0].mean().item() > p0_before


@pytest.mark.parametrize("act_mode", MODES)
def test_ponder_value_is_count_plus_remainder(act_mode):
    """N + R: same as the count, plus a remainder between 0 and 1."""
    ids = _ids()
    with torch.no_grad():
        _, count = _model(act_mode, act_aux_coef=1.0, act_penalty="count")(ids, n_loops=4, return_aux=True)
        _, ponder = _model(act_mode, act_aux_coef=1.0, act_penalty="ponder")(ids, n_loops=4, return_aux=True)
    diff = (ponder - count).sum().item()
    assert 0.0 <= diff <= 1.0 + 1e-6


def test_ponder_is_a_no_op_without_halting():
    """act_mode="last" has no halting probabilities, so both penalties are the plain count."""
    ids = _ids()
    with torch.no_grad():
        _, count = _model("last", act_aux_coef=1.0, act_penalty="count")(ids, n_loops=4, return_aux=True)
        _, ponder = _model("last", act_aux_coef=1.0, act_penalty="ponder")(ids, n_loops=4, return_aux=True)
    assert torch.equal(count, ponder)


def test_invalid_act_penalty_is_rejected():
    with pytest.raises(ValueError):
        _model("standard", act_aux_coef=1.0, act_penalty="bogus")


@pytest.mark.parametrize("act_mode", MODES)
def test_main_loss_does_train_halting_head(act_mode):
    """Control: the halting head is wired into the graph, so the tests above are meaningful."""
    m = _model(act_mode, act_aux_coef=0.0)
    ids = _ids()
    logits = m(ids, n_loops=4)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    g = _halt_grad(m)
    assert g is not None and g.abs().sum().item() > 0

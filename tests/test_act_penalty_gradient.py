"""
ACT ponder penalty: the halting head receives NO gradient from it.

AnthosRecurrentBlock computes `act_aux = loops_used.mean()`, and `loops_used`
is a sum of `still_running.float()`: a count built from boolean flags, with no
path back to the halting probabilities `p`. So `act_aux_coef` adds a number to
the loss but cannot teach the model to stop looping earlier. Only the main loss
(through the p-weighted output mix) trains the halting head.

These tests pin down that behaviour. If the penalty is ever made differentiable
(for example Graves' ponder cost N + remainder), the first test will fail: flip
its assertion and update this docstring.
"""

import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from anthos.main import Anthos, AnthosConfig

T = 8


def _model(act_mode: str, act_aux_coef: float) -> Anthos:
    cfg = AnthosConfig(
        vocab_size=100, dim=64, n_heads=4, n_kv_heads=2, max_seq_len=64,
        max_loop_iters=4, prelude_layers=1, coda_layers=1, n_thought_tokens=4,
        attn_type="gqa", n_experts=4, n_shared_experts=1, n_experts_per_tok=2,
        expert_dim=32, act_mode=act_mode,
        # isolate the ACT penalty: every other auxiliary term off
        act_aux_coef=act_aux_coef, moe_aux_coef=0.0,
        prerouter_loss_coef=0.0, zloss_coef=0.0,
    )
    torch.manual_seed(0)
    return Anthos(cfg).train()


def _halt_grad(m: Anthos) -> torch.Tensor | None:
    return m.recurrent.act.halt.weight.grad


@pytest.mark.parametrize("act_mode", ["standard", "remainder"])
def test_act_penalty_sends_no_gradient_to_halting_head(act_mode):
    m = _model(act_mode, act_aux_coef=1.0)
    ids = torch.randint(0, 100, (2, T))
    _, aux = m(ids, n_loops=4, return_aux=True)

    # The penalty is real and non-zero in the loss...
    assert aux.sum().item() > 0

    # ...but it cannot move the halting head.
    if aux.requires_grad:
        aux.sum().backward()
    g = _halt_grad(m)
    assert g is None or g.abs().sum().item() == 0.0, (
        "ACT penalty now reaches the halting head: it has been made "
        "differentiable. Update this test and its docstring."
    )


@pytest.mark.parametrize("act_mode", ["standard", "remainder"])
def test_main_loss_does_train_halting_head(act_mode):
    """Control: the halting head is wired into the graph, so the test above is meaningful."""
    m = _model(act_mode, act_aux_coef=0.0)
    ids = torch.randint(0, 100, (2, T))
    logits = m(ids, n_loops=4)
    loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]), ids[:, 1:].reshape(-1))
    loss.backward()
    g = _halt_grad(m)
    assert g is not None and g.abs().sum().item() > 0

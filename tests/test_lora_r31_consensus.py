"""Exercise the signal/noise equality, dual update, and deployable caps."""

import torch

from experiments.pamf_lora_main.w24_observation_residual import chirp_shape
from experiments.pamf_lora_main.w24_r31_consensus import SignalNoiseConsensus, consensus_losses
from experiments.pamf_lora_main.w24_r31_consensus_fit import verify_geometry
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_consensus_recovers_identity_in_zero_residual_branch():
    model = SignalNoiseConsensus(dual_feedback=True)
    with torch.no_grad():
        for head in (model.signal.direct, model.noise.mix[-1]):
            head.weight.zero_()
            head.bias.zero_()
        observed = torch.randn(1, 8, 1024, dtype=torch.complex64)
        stages = model.separate(observed, observed, torch.zeros_like(observed))
        for stage in stages:
            torch.testing.assert_close(stage.signal, torch.zeros_like(observed), atol=0., rtol=0.)
            torch.testing.assert_close(stage.noise, observed, atol=0., rtol=0.)
            torch.testing.assert_close(stage.gap, torch.zeros_like(observed), atol=0., rtol=0.)


def test_dual_only_changes_later_steps_and_both_branches_receive_gradient():
    torch.manual_seed(89)
    batch = 2
    base = torch.randn(batch, 8192, dtype=torch.complex64)
    observed = base + .15 * torch.randn_like(base)
    active = torch.tensor([True, False])
    old = chirp_shape(.01 * torch.randn_like(base), base)
    radius = torch.tensor([2., 2.])
    inputs = observed, base - old, base, old, radius, active
    origin = realize_edit(.01 * torch.randn_like(base), base, old, radius, active)
    nominal = realize_edit(.018 * torch.randn_like(base), base, old, radius, active)
    target = .04 * torch.randn_like(base)
    teacher = realize_edit(target, base, old, radius, active)
    alternating = SignalNoiseConsensus(dual_feedback=False)
    dual = SignalNoiseConsensus(dual_feedback=True)
    dual.load_state_dict(alternating.state_dict())
    with torch.no_grad():
        control, stages, *_ = alternating(inputs, nominal, origin)
    result = dual(inputs, nominal, origin)
    outputs, dual_stages, *_ = result
    torch.testing.assert_close(outputs[1], control[1], atol=0., rtol=0.)
    assert torch.count_nonzero(stages[-1].projected_signal - dual_stages[-1].projected_signal)
    verify_geometry(inputs, nominal, origin, result)
    risk, metrics = consensus_losses(lambda wave: wave[..., 24:-24], inputs, target, teacher, nominal, origin, result)
    risk.backward()
    assert torch.isfinite(metrics).all()
    for kernel in (dual.noise.mix[-1].weight, dual.signal.direct.weight):
        assert torch.isfinite(kernel.grad).all() and torch.count_nonzero(kernel.grad)

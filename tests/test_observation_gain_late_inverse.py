import math

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_clean_probe import IdentityAction
from experiments.pamf_lora_main.observation_gain_train import (
    factorized_late_action_error, objective, source_phase_cycles, source_probe_rotation,
)
from experiments.pamf_lora_main.shared_iq_restorer import PacketTiming, TimedReceiveAction, delay_wave
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("length", [256, 8192])
def test_late_inverse_supervision_matches_source_only_equation_and_detaches_other_terms(length):
    torch.manual_seed(185)
    cfg = config(source.LATE_INVERSE_SUPERVISION_RUN, "late_inverse")
    control = config(source.REFINED_RECEIVER_RUN, "refined_receiver")
    assert cfg["model"] == control["model"] and cfg["optimizer"] == control["optimizer"]
    assert cfg["loss"] == {**control["loss"], "late_inverse": .375}
    model = gain.ObservationGainRestorer(cfg["model"])
    old = gain.ObservationGainRestorer(control["model"])
    old.load_state_dict(model.state_dict())
    clean = torch.randn(2, length, dtype=torch.complex64)
    signal = (.79 + .11j) * clean
    probe = torch.randn_like(clean)
    noise = .15 * torch.randn(2, 2, length, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, noise=noise,
                 observed=signal[:, None] + noise, causal=torch.tensor([False, True]),
                 action_probe=probe, probe_forward_target=.79 * probe, probe_adjoint_target=.79 * probe)
    loss, terms = objective(model, batch, cfg["loss"])
    assert torch.isfinite(loss)
    obs = batch["observed"].flatten(0, 1)
    target = clean.repeat_interleave(2, dim=0)
    with torch.no_grad():
        restored = model._restore(obs, capture=True, capture_joint=True)
        equation = restored.stages[1].equation
        scale = gain.rms(obs)
        s = signal.repeat_interleave(2, dim=0) / scale
        rhs = equation.weight * equation.action.adjoint(s - equation.action.apply(equation.state))
        rhs = rhs + .05 * equation.weight * restored.timing.advance(s) - equation.state + equation.prior_rhs
        expected = (gain.power(equation.solve(rhs) * scale - target) / gain.power(target).clamp_min(1e-5)).mean()
        torch.testing.assert_close(terms["late_inverse"], expected)
        torch.testing.assert_close(model(obs), old(obs), rtol=0., atol=0.)
    links = [model.fir.net[-1].bias, model.phase[-1].bias, model.stage.direction.bias, model.stage.prior.bias]
    fir, phase, disturbance, prior = torch.autograd.grad(terms["late_inverse"], links, allow_unused=True)
    assert fir is not None and bool(fir.norm() > 0.)
    assert phase is not None and bool(phase.norm() > 0.)
    assert disturbance is None and prior is None

@pytest.mark.parametrize("length", [256, 8192])
def test_factorized_late_action_uses_known_pose_only_in_source_loss(length):
    torch.manual_seed(189)
    recipe = config(source.FACTORIZED_ACTION_RUN, "factorized_action")
    baseline = config(source.CARRIED_RECEIVER_RUN, "carried_receiver")
    assert recipe["model"] == baseline["model"] and recipe["optimizer"] == baseline["optimizer"]
    assert recipe["loss"] == {**baseline["loss"], "late_factorized_action": .375}
    model = gain.ObservationGainRestorer(recipe["model"])
    old = gain.ObservationGainRestorer(baseline["model"])
    old.load_state_dict(model.state_dict())
    clean = torch.randn(2, length, dtype=torch.complex64)
    position = torch.arange(length) * (2 * math.pi / length)
    rotated = clean * torch.polar(torch.ones_like(position), .75 * position)
    causal = torch.tensor([False, True])
    signal = .86 * rotated
    probe = torch.randn_like(clean)
    noise = .12 * torch.randn(2, 2, length, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, noise=noise, causal=causal,
                 observed=signal[:,None] + noise, action_probe=probe,
                 probe_forward_target=.83j * probe, probe_adjoint_target=-.83j * probe)
    loss, terms = objective(model, batch, recipe["loss"])
    assert torch.isfinite(loss)
    observed = batch["observed"].flatten(0,1)
    p = probe.repeat_interleave(2,dim=0)
    ref = clean.repeat_interleave(2,dim=0)
    causal = causal.repeat_interleave(2)
    noiseless = signal.repeat_interleave(2,dim=0)
    with torch.no_grad():
        result = model._restore(observed,capture=True,capture_joint=True,reference=ref)
        late = result.stages[1].equation.action
        cycles = source_phase_cycles(ref,noiseless,causal,8.)
        phase = cycles[:,None] * (position - position.mean())
        unit = torch.polar(torch.ones_like(phase),phase)
        shape = late.channel
        delayed = torch.where(causal[:, None], delay_wave(ref * unit, late.timing.lag), ref * unit)
        product = (delayed.conj() * noiseless).masked_fill(
            causal[:, None] & (torch.arange(length)[None,:] < late.timing.lag), 0.)
        phase_offset = torch.angle(product.mean(-1,keepdim=True))
        rotation = (shape.receive_amplitude / shape.response_normalizer) * unit * torch.polar(
            torch.ones_like(phase_offset), phase_offset)
        timed = late.timing._replace(gate=causal[:,None].to(late.timing.gate))
        operator = late._replace(channel=shape._replace(rotation=rotation),timing=timed)
        expected = (gain.power(operator.apply(p) - .83j*p) + gain.power(operator.adjoint(p) + .83j*p)) / (
            2. * gain.power(.83*p).clamp_min(1e-5))
        torch.testing.assert_close(terms["late_factorized_action"],expected.mean())
        torch.testing.assert_close(model(observed),old(observed),rtol=0.,atol=0.)
    params=(model.fir.net[-1].bias,model.receive_gain.bias,model.phase[-1].bias,model.stage.direction.bias)
    gradients=torch.autograd.grad(terms["late_factorized_action"],params,allow_unused=True)
    assert all(value is not None and bool(value.norm() > 0.) for value in gradients[:2])
    assert gradients[2:] == (None,None)

def test_source_probe_rotation_preserves_nonzero_reference_phase_with_uneven_energy():
    length = 256
    t = torch.linspace(-1., 1., length)
    causal = torch.tensor([False, True])
    reference = torch.complex((t + 1.1).square(), torch.zeros_like(t)).repeat(2,1)
    cycles = torch.tensor([.75, -1.25])
    known_angle = cycles[:, None] * (math.pi * (length-1) / length) * t + torch.tensor([[.57], [-.72]])
    known_rotation = torch.polar(torch.ones_like(known_angle),known_angle)
    unit = torch.ones(2, 1)
    timing = PacketTiming(torch.zeros(2, 1), causal[:, None].float(), 24)
    known_action = TimedReceiveAction(gain.ReceiveAction(IdentityAction(),known_rotation,None,unit,unit), timing)
    signal = known_action.apply(reference)
    fitted = source_probe_rotation(reference,signal,causal,cycles,timing.lag)
    torch.testing.assert_close(fitted,known_rotation,rtol=2e-6,atol=2e-6)
    probe = torch.randn_like(reference)
    error = factorized_late_action_error(known_action,probe,known_action.apply(probe),
                                         known_action.adjoint(probe),causal,fitted)
    assert error < 1e-11

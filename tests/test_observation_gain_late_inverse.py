import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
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

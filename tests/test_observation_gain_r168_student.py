import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_joint_dose import config


@pytest.mark.parametrize("variant,length", [("ridge005", 256), ("ridge015", 8192)])
@torch.no_grad()
def test_blind_r168_solves_around_the_actual_corrected_observation(variant, length):
    torch.manual_seed(172)
    cfg = config(source.R168_STUDENT_RUN, variant)
    model = gain.ObservationGainRestorer(cfg["model"]).eval()
    model.stage.direction.bias.fill_(.12)
    model.stage.innovation_gain.net[-1].bias.fill_(.2)
    iq = .06 * torch.randn(1, length, dtype=torch.complex64)
    result = model._restore(iq, capture=True, capture_joint=True)
    scale = gain.rms(iq)
    beta = 1. / cfg["model"]["physical_inverse_ridge"]
    for stage in result.stages:
        eq = stage.equation
        assert eq.precision is None and eq.diagonal is None and eq.steps == 12 and eq.weight == beta
        carried = stage.observation_offset if stage.observation_offset is not None else torch.zeros_like(iq)
        adjusted = (iq - carried - stage.noise - stage.joint_dose * stage.innovation_edit) / scale
        predicted = stage.trajectory[2] / scale
        rhs = beta * eq.action.adjoint(adjusted) + .05 * beta * result.timing.advance(adjusted) + eq.prior_rhs
        lhs = predicted + beta * eq.action.adjoint(eq.action.apply(predicted))
        torch.testing.assert_close(lhs, rhs, rtol=2e-4, atol=2e-5)
    torch.testing.assert_close(model(iq), result.stages[-1].trajectory[2], rtol=0, atol=0)
    assert model(iq).size(-1) == length


def test_simulator_noiseless_reference_is_supervision_only():
    cfg = config(source.R168_STUDENT_RUN, "ridge005")
    model = gain.ObservationGainRestorer(cfg["model"])
    torch.manual_seed(172)
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    channel = .91 + .14j
    signal = channel * clean
    noise = .2 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=channel * probe, probe_adjoint_target=channel.conjugate() * probe)
    assert cfg["loss"]["first_measurement_target"] == "noiseless"
    loss, terms = objective(model, batch, cfg["loss"])
    assert bool(terms["first_measurement"].isfinite()) and bool(loss.isfinite())
    terms["first_measurement"].backward()
    assert model.stage.innovation_gain.net[-1].bias.grad.norm() > 0.
    assert model.stage.direction.bias.grad.norm() > 0.
    assert model(clean).shape == clean.shape



@torch.no_grad()
def test_first_stage_gain_changes_inverse_and_the_next_innovation():
    # A stronger ridge leaves a nonzero residual even at the identity initialization.
    cfg = config(source.R168_STUDENT_RUN, "ridge015")
    model = gain.ObservationGainRestorer(cfg["model"]).eval()
    model.stage.direction.bias.fill_(.12)
    model.stage.innovation_gain.net[-1].bias.fill_(.4)
    torch.manual_seed(172)
    iq = torch.randn(2, 256, dtype=torch.complex64)
    recovered = model._restore(iq, capture=True, capture_joint=True)
    no_first_gain = model._restore(iq, capture=True, capture_joint=True, fixed_joint_dose=(0., None))

    a, b = recovered.stages[0], no_first_gain.stages[0]
    torch.testing.assert_close(a.trajectory[1], b.trajectory[1], rtol=0, atol=0)
    assert (a.trajectory[2] - b.trajectory[2]).abs().mean() > 1e-5
    second, second_without_gain = recovered.stages[1], no_first_gain.stages[1]
    assert (second.observation_offset - second_without_gain.observation_offset).abs().mean() > 1e-5
    assert (second.trajectory[0] - second_without_gain.trajectory[0]).abs().mean() > 1e-5

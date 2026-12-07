import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from test_observation_gain_projected_direction import RECIPE


def config(run, arm):
    return source.recipe_for(RECIPE, source.TRIALS[run][arm])


def test_source_dose_is_the_projection_in_the_same_normal_equation():
    class Diagonal:
        def apply(self, x):
            return x * torch.tensor([1., 2., .35], dtype=x.real.dtype)

        adjoint = apply

    u = torch.tensor([[.7 + .2j, .8 - .7j, -.71 + .15j]], dtype=torch.complex128)
    b = torch.tensor([[.2 - .2j, .3 + .1j, .48 - .65j]], dtype=torch.complex128)
    state = torch.zeros_like(u)
    equation = gain.JointEquation(state, u, b, Diagonal(), .7, 4, None, .6)
    inv = (1.6 + .7 * torch.tensor([1., 4., .35 ** 2], dtype=u.real.dtype)).reciprocal()
    reference = inv * (b + .31 * u)
    dose, usable = gain.joint_dose_target(equation, b, u, reference)
    torch.testing.assert_close(dose, torch.full_like(dose, .31), atol=1e-7, rtol=0)
    assert 0. < usable.item() < 1.
    zero_dose, zero_usable = gain.joint_dose_target(equation, b, state, reference)
    assert zero_dose.item() == zero_usable.item() == 0.


@pytest.mark.parametrize("length", (256, 8192))
def test_source_reference_does_not_enter_the_two_deployed_solves(length):
    torch.manual_seed(157)
    old = gain.ObservationGainRestorer(config(source.DELIVERED_TRAJECTORY_RUN, "clean_solved")["model"]).eval()
    torch.manual_seed(157)
    model = gain.ObservationGainRestorer(config(source.JOINT_DOSE_RUN, "dose_source_calibrated")["model"]).eval()
    for key,val in old.state_dict().items():
        torch.testing.assert_close(model.state_dict()[key], val, atol=0, rtol=0)
    with torch.no_grad():
        for layer in (old, model):
            layer.coarse.net[-1].bias.fill_(.3)
            layer.stage.prior.bias.fill_(.3)
            layer.stage.innovation_gain.net[-1].bias.fill_(-.2)
    raw = .027 * torch.randn(2, length, dtype=torch.complex64)
    reference = (-.37j * raw).requires_grad_()
    predicted = model._restore(raw, capture=True, capture_joint=True)
    calibrated = model._restore(raw, joint_dose_reference=reference)
    torch.testing.assert_close(predicted.restored, calibrated.restored, atol=0, rtol=0)
    for state in predicted.stages:
        torch.testing.assert_close(state.joint_dose, torch.full_like(state.joint_dose, .625))
        eq = state.equation
        torch.testing.assert_close(eq.solve(eq.prior_rhs + eq.observation_rhs) * gain.rms(raw), state.trajectory[2])
    torch.testing.assert_close(model._restore(raw, fixed_joint_dose=1.).restored, old(raw), rtol=1e-5, atol=1e-6)
    assert not torch.allclose(model._restore(raw, fixed_joint_dose=.25).restored, predicted.restored)
    assert calibrated.joint_dose_error.isfinite()
    calibrated.joint_dose_error.backward()
    assert reference.grad is None and model.joint_dose.net[-1].weight.grad.norm() > 0.
    assert all(p.grad is None for key,p in model.named_parameters() if not key.startswith("joint_dose."))


def test_calibration_is_the_only_difference_between_the_training_arms():
    base = config(source.JOINT_DOSE_RUN, "dose_end_to_end")
    calibrated = config(source.JOINT_DOSE_RUN, "dose_source_calibrated")
    assert calibrated == {**base, "loss": {**base["loss"], "joint_dose_calibration": .375}}
    model = gain.ObservationGainRestorer(calibrated["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.91 + .14j) * clean
    noise = .18 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.91 + .14j) * probe, probe_adjoint_target=(.91 - .14j) * probe)
    unsupervised, terms = objective(model, batch, base["loss"])
    assert "joint_dose_calibration" not in terms
    supervised, terms = objective(model, batch, calibrated["loss"])
    assert terms["joint_dose_calibration"].isfinite()
    torch.testing.assert_close(supervised - unsupervised, .375 * terms["joint_dose_calibration"], atol=1e-5, rtol=1e-4)

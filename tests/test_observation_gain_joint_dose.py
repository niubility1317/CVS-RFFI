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


def test_stage_dose_changes_only_the_registered_solve_and_recomputes_later_innovation():
    from experiments.pamf_lora_main import observation_gain_stage_dose as diagnostic

    torch.manual_seed(159)
    cfg = config(source.JOINT_DOSE_RUN, "dose_source_calibrated")["model"]
    model = gain.ObservationGainRestorer(cfg).eval()
    raw = .031 * torch.randn(2, 256, dtype=torch.complex64)
    with torch.no_grad():
        model.stage.prior.bias.fill_(.3)
        model.stage.innovation_gain.net[-1].bias.fill_(-.2)
        model.joint_dose.net[-1].weight.fill_(2.)
        waves, stats = diagnostic.readouts(model, raw, None, None)
        outputs = dict(zip(diagnostic.MODES, waves, strict=True))
        torch.testing.assert_close(outputs["quarter_both"], model._restore(raw, fixed_joint_dose=.25).restored, rtol=0, atol=0)
        torch.testing.assert_close(outputs["full_both"], model._restore(raw, fixed_joint_dose=1.).restored, rtol=0, atol=0)
        assert all(len(value) == len(raw) for value in stats.values())
        assert stats["quarter_first_stage1_alpha"] == [.25] * len(raw)
        assert stats["quarter_first_stage2_alpha"] == [1.] * len(raw)
        assert stats["quarter_first_learned_second_stage2_alpha"] != stats["learned_stage2_alpha"]
        assert stats["learned_first_quarter_second_stage1_alpha"] == stats["learned_stage1_alpha"]
        assert stats["learned_first_quarter_second_stage2_innovation_rms"] == stats["learned_stage2_innovation_rms"]
        assert stats["quarter_first_stage2_innovation_rms"] != stats["full_both_stage2_innovation_rms"]
        assert not torch.allclose(outputs["quarter_first"], outputs["quarter_second"])

    for invalid in ((.25,), (.25, None, 1.), (.25, float("nan")), (None, 1.3)):
        with pytest.raises(ValueError, match="bounded stage doses"):
            model._restore(raw, fixed_joint_dose=invalid)
    with pytest.raises(ValueError, match="native learned source equation"):
        model._restore(raw, fixed_joint_dose=(None, .25), joint_dose_reference=raw)


def test_stage_dose_factorial_uses_paired_packets_with_the_registered_sign():
    import numpy as np
    from experiments.pamf_lora_main import observation_gain_stage_dose as diagnostic

    full, first, second, both = (np.asarray(vals, dtype=bool) for vals in (
        (1, 0, 0, 1), (0, 1, 0, 1), (0, 1, 0, 1), (1, 0, 1, 1),
    ))
    np.testing.assert_array_equal(diagnostic.interaction({
        "full_both": full, "quarter_first": first, "quarter_second": second, "quarter_both": both,
    }), np.array([2, -2, 1, 0]))

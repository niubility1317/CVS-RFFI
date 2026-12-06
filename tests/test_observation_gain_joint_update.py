import numpy as np
import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_clean_source as source
from experiments.pamf_lora_main.observation_gain_train import objective
from experiments.pamf_lora_main.shared_iq_restorer import solve_receive_increment
from test_observation_gain_projected_direction import RECIPE


def config(arm):
    return source.recipe_for(RECIPE, source.TRIALS[source.JOINT_UPDATE_RUN][arm])


def test_joint_solve_matches_dense_normal_equation():
    generator = torch.Generator().manual_seed(145)
    a = torch.randn(5, 5, dtype=torch.complex128, generator=generator) / 3.
    rhs = torch.randn(2, 5, dtype=torch.complex128, generator=generator)
    precision = torch.linspace(.23, .92, 5, dtype=torch.float64)
    diagonal = torch.linspace(0., 3., 5, dtype=torch.float64)

    class Action:
        def apply(self, value):
            return (a @ value.unsqueeze(-1)).squeeze(-1)

        def adjoint(self, value):
            return (a.mH @ value.unsqueeze(-1)).squeeze(-1)

    weight = .7
    matrix = torch.diag(1. + diagonal) + weight * a.mH @ torch.diag(precision.to(a.dtype)) @ a
    solution = solve_receive_increment(rhs, Action(), weight, 6, lambda value: value * precision, diagonal=diagonal)
    torch.testing.assert_close(solution, torch.linalg.solve(matrix, rhs.T).T, atol=1e-10, rtol=1e-10)
    zero = solve_receive_increment(torch.zeros_like(rhs), Action(), weight, 4, diagonal=diagonal)
    torch.testing.assert_close(zero, torch.zeros_like(zero))


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_joint_update_keeps_precision_independent_of_current_prior_and_native_length(length):
    torch.manual_seed(145)
    raw = .027 * torch.randn(2, length, dtype=torch.complex64)
    model = gain.ObservationGainRestorer(config("calibrated")["model"]).eval()
    model.stage.prior.bias.copy_(torch.tensor([-.15, .32]))
    model.precision_gain.net[-1].weight.fill_(.27)
    model.joint_stability.net[-1].bias.fill_(.31)
    learned = model._restore(raw, capture=True)
    zero_prior = model._restore(raw, capture=True, second_prior_fraction=0.)
    fixed = model._restore(raw, capture=True, fixed_joint_stability=True)
    off = model._restore(raw, capture=True, solve_gain_mode="off")
    assert learned.restored.shape == raw.shape and learned.restored.isfinite().all()
    for left, right in zip(learned.stages[1].precision_gain, zero_prior.stages[1].precision_gain, strict=True):
        torch.testing.assert_close(left, right, atol=0, rtol=0)
    assert not torch.allclose(learned.restored, fixed.restored)
    assert not torch.allclose(learned.restored, zero_prior.restored)
    assert all(stage.precision_gain is None for stage in off.stages)
    assert learned.stages[1].joint_stability.shape == raw.shape


def test_independent_scoring_compares_calibrated_cg_with_both_trained_controls_and_fixed_readout():
    arms = tuple(source.TRIALS[source.JOINT_UPDATE_RUN])
    modes = source.readouts(source.JOINT_UPDATE_RUN)
    scenes = len(source.original.VIEWS)
    labels = len(source.original.CONTROLS) + len(source.original.READOUTS)
    truth = np.zeros(10, dtype=np.int16)
    old = np.zeros((scenes, labels, len(truth)), dtype=np.int16)
    decisions = np.zeros((scenes, len(arms), len(modes), len(truth)), dtype=np.int16)
    decisions[:, arms.index("calibrated"), modes.index("fixed_joint_stability"), 0] = 1
    decisions[:, arms.index("fixed"), modes.index("final"), 1:3] = 1
    decisions[:, arms.index("undamped"), modes.index("final"), 2:5] = 1
    edit = np.zeros((scenes, len(arms), len(truth)))
    cfg = dict(source_screen=dict(bootstrap_seed=145, draws=20, subgroup_min_packets=10, subgroup_max_drop_pp=3.,
                                  clean_noninferiority_pp=.5, low_view_noninferiority_pp=.5))
    scores = source.evaluate(truth, truth, truth, decisions, edit, old, cfg, arms, modes=modes)
    result = scores["calibrated"]
    assert result["vs_fixed_joint_stability"]["scenes"]["clean"]["delta_pp"] == pytest.approx(10.)
    assert result["matched_fixed"]["scenes"]["clean"]["delta_pp"] == pytest.approx(20.)
    assert result["matched_undamped"]["scenes"]["clean"]["delta_pp"] == pytest.approx(30.)


@pytest.mark.parametrize("arm", ("undamped", "fixed", "calibrated"))
def test_joint_update_trains_the_actual_deployed_equation(arm):
    torch.manual_seed(145)
    cfg = config(arm)
    model = gain.ObservationGainRestorer(cfg["model"])
    clean, probe = (torch.randn(2, 256, dtype=torch.complex64) for _ in range(2))
    signal = (.83 + .15j) * clean
    noise = .25 * torch.randn(2, 2, 256, dtype=torch.complex64)
    batch = dict(clean=clean, reference=clean, signal=signal, observed=signal[:, None] + noise, noise=noise,
                 causal=torch.tensor([False, True]), action_probe=probe,
                 probe_forward_target=(.83 + .15j) * probe, probe_adjoint_target=(.83 - .15j) * probe)
    loss, losses = objective(model, batch, cfg["loss"])
    assert loss.isfinite()
    loss.backward()
    assert model.stage.prior.bias.grad.isfinite().all() and model.stage.prior.bias.grad.norm() > 0.
    if arm == "calibrated":
        assert losses["joint_stability"].isfinite()
        assert model.joint_stability.net[-1].weight.grad.isfinite().all()
        assert model.joint_stability.net[-1].weight.grad.norm() > 0.

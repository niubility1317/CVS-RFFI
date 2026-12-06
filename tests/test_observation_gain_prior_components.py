import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_bounded_activation import config


def test_pointwise_components_align_with_the_local_carrier():
    state = torch.tensor([[1., 1j, -.55, .2j, 0.]])
    edit = torch.tensor([[2 + 3j, 2 + 3j, 2 + 3j, 2 + 3j, 2 + 3j]])
    support, amplitude, tangent = probe.prior_components(state, edit)
    assert support.tolist() == [[True, True, True, False, False]]
    torch.testing.assert_close(amplitude, torch.tensor([[2 + 0j, 3j, 2 + 0j, 0j, 0j]]))
    torch.testing.assert_close(tangent, torch.tensor([[3j, 2 + 0j, 3j, 0j, 0j]]))
    torch.testing.assert_close((amplitude.conj() * tangent).real, torch.zeros_like(state.real))


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_actual_second_prior_matches_dose_and_retains_first_stage(length):
    torch.manual_seed(143)
    raw = .031 * torch.randn(2, length, dtype=torch.complex64)
    model = gain.ObservationGainRestorer(config("radial")["model"]).eval()
    model.phase[-1].bias[0] = .23
    model.stage.prior.bias.copy_(torch.tensor([.2, .75]))
    waves, metrics = probe.component_prior_readouts(model, raw, None, None)
    results = dict(zip(probe.PRIOR_COMPONENT_MODES, waves, strict=True))
    unmodified = model._restore(raw, capture=True)
    half = model._restore(raw, capture=True, second_prior_fraction=.5)
    torch.testing.assert_close(results["learned"], unmodified.restored, atol=0, rtol=0)
    torch.testing.assert_close(results["scalar_half"], half.restored, atol=0, rtol=0)
    torch.testing.assert_close(results["first_solved"], unmodified.timing.apply(unmodified.stages[0].trajectory[2]),
                               atol=0, rtol=0)
    for arm in probe.PRIOR_COMPONENT_ARMS:
        assert all(metrics[f"{arm}_dose_match"])
        assert results[arm].shape == raw.shape
        assert not torch.allclose(results[arm], results[f"{arm}_prior"])
    assert not torch.allclose(results["amplitude_weighted_prior"], results["tangent_weighted_prior"])
    assert not torch.allclose(results["amplitude_weighted"], results["tangent_weighted"])


def test_physical_overlap_distinguishes_duplicate_and_cancelling_edits():
    correction = torch.tensor([[2 + 2j, 0], [2 + 2j, 0], [0, 0]], dtype=torch.complex64)
    edit = torch.tensor([[3 + 1j, 1], [-3 - 1j, 1], [3, -1]], dtype=torch.complex64)
    unit, coordinate = probe.prior_solve_overlap(edit, correction)
    assert (coordinate[:, 0].sign() == torch.tensor([1., -1., 0.])).all()
    torch.testing.assert_close(probe.precise_prior_norm(unit)[:, 0], torch.tensor([1., 1., 0.]))
    remainder = edit - unit * coordinate
    torch.testing.assert_close((unit.conj() * remainder).sum(-1).real, torch.zeros(3))


@pytest.mark.parametrize("length", (256, 8192))
@torch.no_grad()
def test_physics_axis_is_the_actual_second_solve_and_arms_match_dose(length):
    torch.manual_seed(144)
    raw = .031 * torch.randn(2, length, dtype=torch.complex64)
    model = gain.ObservationGainRestorer(config("radial")["model"]).eval()
    model.stage.prior.bias.copy_(torch.tensor([-.19, .81]))
    waves, metrics = probe.prior_solve_overlap_readouts(model, raw, None, None)
    results = dict(zip(probe.PRIOR_SOLVE_MODES, waves, strict=True))
    expected = model._restore(raw, second_prior_fraction=0.).restored
    torch.testing.assert_close(results["physics_only"], expected, atol=0, rtol=0)
    assert not torch.allclose(results["first_solved"], results["physics_only"])
    assert not torch.allclose(results["dampen_aligned"], results["dampen_opposing"])
    for mode in probe.PRIOR_SOLVE_MODES[5:]:
        assert all(metrics[f"{mode}_dose_match"])

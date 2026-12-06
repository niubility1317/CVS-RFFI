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

import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_canonical_prior import recipe


def test_radial_prior_keeps_angle_and_bounds_pole_neighborhoods():
    z = torch.tensor([[0, 1e-13 + 2e-14j, .1 + 1.53j, .6 - 1.565j, 20 + 30j]], dtype=torch.complex128)
    assert (z.tanh().abs() > 1).any()
    out = probe.radial_prior_activation(z)
    assert (out.abs() <= 1.).all() and out.isfinite().all()
    assert out[0, 0] == 0.
    torch.testing.assert_close((out[0, 1:] / z[0, 1:]).imag, torch.zeros_like(z.real[0, 1:]))
    assert ((out[0, 1:] / z[0, 1:]).real > 0).all()


@pytest.mark.parametrize("length", (256, 8192))
def test_clip_and_radial_use_real_paths_and_matched_norm_is_exact(length):
    torch.manual_seed(142)
    model = gain.ObservationGainRestorer(recipe("canonical_prior")["model"]).eval()
    raw = .035 * torch.randn(2, length, dtype=torch.complex64)
    with torch.no_grad():
        model.phase[-1].bias[0] = .2
        model.stage.prior.bias.copy_(torch.tensor([.1, 1.2]))
        waves, facts = probe.complex_prior_readouts(model, raw, None, None)
        legacy = model(raw)
        off = model._restore(raw, solve_gain_mode="off").restored
    torch.testing.assert_close(waves[1], legacy, atol=0, rtol=0)
    torch.testing.assert_close(waves[2], off, atol=0, rtol=0)
    assert len(waves) == len(probe.COMPLEX_PRIOR_MODES)
    for stage in (1, 2):
        assert min(facts[f"learned_stage{stage}_legacy_peak"]) > 1.5
        assert max(facts[f"clipped_complex_stage{stage}_used_activation_peak"]) <= 1.000001
        assert max(facts[f"radial_stage{stage}_used_activation_peak"]) <= 1.
        assert all(facts[f"radial_matched_stage{stage}_dose_match"])
    assert not torch.allclose(waves[1], waves[3])
    assert not torch.allclose(waves[4], waves[5])

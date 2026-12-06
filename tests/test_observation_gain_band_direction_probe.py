import pytest
import torch

from experiments.pamf_lora_main import observation_gain as gain
from experiments.pamf_lora_main import observation_gain_residual_oracle as probe
from test_observation_gain_canonical_prior import recipe
from test_observation_gain_prior_action_probe import SourceAction


@pytest.mark.parametrize("length", (256, 8192))
def test_signed_band_support_moves_energy_at_the_absolute_reference_dose(length):
    torch.manual_seed(140)
    spectrum = torch.randn(2, length, dtype=torch.complex64).reshape(2, 16, -1)
    support = spectrum.clone()
    support[:, :8] *= -1
    def inverse(x):
        return torch.fft.ifft(x.flatten(1), norm="ortho")

    update, cue = inverse(spectrum), inverse(support)
    scalar = .31 * update
    directed, alignment, fallback = probe.band_direction_update(update, cue, scalar, 16)
    torch.testing.assert_close(probe.packet_norm(directed), probe.packet_norm(scalar))
    torch.testing.assert_close(alignment[:, :8], torch.full_like(alignment[:, :8], -1))
    torch.testing.assert_close(alignment[:, 8:], torch.ones_like(alignment[:, 8:]))
    assert not fallback.any()
    spectrum_out = torch.fft.fft(directed, norm="ortho").reshape_as(spectrum)
    estimated_weights = (spectrum_out / spectrum).real.mean(-1)
    torch.testing.assert_close(estimated_weights[:, 8:].mean(-1) / estimated_weights[:, :8].mean(-1), torch.full((2,), 7.))
    no_update, _, fallback = probe.band_direction_update(torch.zeros_like(update), cue, scalar, 16)
    torch.testing.assert_close(no_update, scalar, rtol=0, atol=0)
    assert fallback.all()


@pytest.mark.parametrize("length", (256, 8192))
def test_both_live_edits_match_scalar_abs_norm_on_different_state_paths(length):
    torch.manual_seed(141)
    model = gain.ObservationGainRestorer(recipe("canonical_prior")["model"]).eval()
    clean = .021 * torch.randn(2, length, dtype=torch.complex64)
    exact = SourceAction()
    signal = exact.apply(clean)
    raw = signal + .009 * torch.randn_like(signal)
    with torch.no_grad():
        model.phase[-1].bias[0] = .2
        model.stage.prior.weight.normal_(std=.025)
        model.stage.prior.bias.fill_(.21)
        waves, facts = probe.band_direction_readouts(model, raw, signal, probe.PriorReference(clean, exact))
        earlier, _ = probe.stage_balance_readouts(model, raw, None, None)
    for a, b in zip(waves[:4], [earlier[0], earlier[1], earlier[2], earlier[-1]], strict=True):
        torch.testing.assert_close(a, b, atol=0, rtol=0)
    assert len(waves) == len(probe.BAND_MODES)
    for mode in probe.BAND_MODES[4:]:
        assert all(facts[f"{mode}_stage1_dose_match"])
        assert all(facts[f"{mode}_stage2_dose_match"])
        assert min(facts[f"{mode}_stage2_relative_redirect"]) > 2e-5

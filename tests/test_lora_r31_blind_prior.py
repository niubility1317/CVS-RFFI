"""Check held-out IQ isolation and calibrated posterior behavior."""

import torch

from experiments.pamf_lora_main.w24_observation_residual import capture_scale, chirp_shape
from experiments.pamf_lora_main.w24_r31_blind_prior import Estimate, FOLDS, MaskedPacketPrior, assimilate
from experiments.pamf_lora_main.w24_r31_blind_prior_fit import verify_readouts, waveform_risk
from experiments.pamf_lora_main.w24_r31_native_transfer import realize_edit


def test_cross_chirp_prior_uses_only_visible_context():
    torch.manual_seed(13)
    local = MaskedPacketPrior(cross_chirp=False).eval()
    shared = MaskedPacketPrior(cross_chirp=True).eval()
    shared.load_state_dict(local.state_dict())
    wave = torch.randn(1, 8, 1024, dtype=torch.complex64)
    with torch.no_grad():
        for phase in range(FOLDS):
            held = shared.phases == phase
            altered = torch.where(held, wave + (7. + 2j), wave)
            expected = shared.fold_prior(wave, phase)
            observed = shared.fold_prior(altered, phase)
            for one, two in zip(expected, observed, strict=True):
                torch.testing.assert_close(one, two, atol=0., rtol=0.)
        other_chirp = wave.clone()
        other_chirp[:, 3] *= (1.5 - .5j)
        torch.testing.assert_close(local.fold_prior(wave, 0).mean[:, 0],
                                   local.fold_prior(other_chirp, 0).mean[:, 0], atol=0., rtol=0.)
        delta = shared.fold_prior(wave, 0).mean[:, 0] - shared.fold_prior(other_chirp, 0).mean[:, 0]
        assert delta.abs().max() > 1e-6

        held = shared.phases == 0
        changed = torch.where(held, wave + (7. + 2j), wave)
        scales = tuple(capture_scale(packet.flatten(-2))[..., None] for packet in (wave, changed))
        priors = [shared.fold_prior(packet / scale, 0) for packet, scale in zip((wave, changed), scales, strict=True)]
        for name, exponent in (('mean', 1), ('diagonal_i', 2), ('diagonal_q', 2)):
            result = [getattr(prior, name) * scale.pow(exponent) for prior, scale in zip(priors, scales, strict=True)]
            torch.testing.assert_close(*result, atol=2e-6, rtol=2e-5)


def test_non_diagonal_posterior_matches_explicit_gaussian_solution():
    mean = torch.tensor([.2 + .4j, .7 - .2j])
    observed = torch.tensor([.3 + .1j, .2 + .8j])
    axis = torch.polar(torch.ones(2), torch.tensor([.3, 1.1]))
    var_i, var_q, corr = torch.tensor([[.1, .7], [.3, .2], [.5, -.4]])
    noise = torch.tensor([.04, .16])
    estimate = Estimate(mean, axis, var_i, var_q, corr)
    cross = corr * (var_i * var_q).sqrt()
    covariance = torch.stack((var_i, cross, cross, var_q), dim=-1).reshape(2, 2, 2)
    adjusted = covariance + noise[:, None, None] * torch.eye(2)
    delta = torch.view_as_real((observed - mean) * axis.conj())
    clean_delta = (covariance @ torch.linalg.solve(adjusted, delta.unsqueeze(-1))).squeeze(-1)
    expected = mean + axis * torch.view_as_complex(clean_delta.contiguous())
    torch.testing.assert_close(assimilate(observed, estimate, noise), expected, atol=1e-6, rtol=1e-6)


def test_exact_source_risk_trains_hidden_prior_and_native_caps_hold():
    torch.manual_seed(41)
    base = torch.randn(2, 8192, dtype=torch.complex64)
    observed = base + .2 * torch.randn_like(base)
    radius = torch.tensor([2., 2.])
    active = torch.tensor([True, False])
    old = chirp_shape(.01 * torch.randn_like(base), base)
    nominal = realize_edit(.01 * torch.randn_like(base), base, old, radius, active)
    origin = torch.zeros_like(nominal)
    inputs = observed, base - old, base, old, radius, active
    model = MaskedPacketPrior(cross_chirp=True)
    risk = waveform_risk(model, observed, base, 1)
    risk.backward()
    assert torch.isfinite(model.readout.weight.grad).all()
    assert torch.count_nonzero(model.readout.weight.grad)
    with torch.no_grad():
        readouts, *_ = model(inputs, nominal, origin)
        verify_readouts(inputs, nominal, origin, readouts)

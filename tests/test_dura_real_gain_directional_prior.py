import torch

from experiments.pamf_lora_main.dura_real_gain_directional_prior import SpectralRadialPrior
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import source_prior_target
from experiments.pamf_uncertainty_restore.models import weighted_map


class IdentityAction:
    def __call__(self, value):
        return value

    adjoint = __call__


def transform(value):
    return torch.fft.fft(value, norm='ortho')


def inverse(value):
    return torch.fft.ifft(value, norm='ortho')


def test_map_adds_radial_precision_and_leaves_orthogonal_penalty_unchanged():
    rng = torch.Generator().manual_seed(42)
    unit = torch.exp(1j * torch.rand(2, 256, generator=rng))
    magnitude = torch.rand(2, 256, generator=rng) + .2
    anchor = inverse(magnitude * unit)
    w = torch.tensor([[.25], [.9]])
    observed, center, initial = torch.randn(3, 2, 256, generator=rng, dtype=torch.complex64)
    variance, prior_variance = torch.tensor([.7, .3]), .35
    likelihood, precision = variance[:, None].reciprocal(), 1. / prior_variance
    baseline = unit.conj() * (likelihood * transform(observed) + precision * transform(center))
    radial = (baseline.real + precision * w * magnitude) / (likelihood + precision * (1. + w))
    quadrature = baseline.imag / (likelihood + precision)
    expected = inverse(unit * torch.complex(radial, quadrature))
    action = IdentityAction()
    result = weighted_map(action, observed, center, variance, prior_variance, steps=2, initial=initial,
                          extra_prior=SpectralRadialPrior(anchor, w))
    torch.testing.assert_close(result, expected, rtol=1e-5, atol=2e-6)
    unmodified = weighted_map(action, observed, center, variance, prior_variance, steps=2, initial=initial)
    disabled = weighted_map(action, observed, center, variance, prior_variance, steps=2, initial=initial,
                            extra_prior=SpectralRadialPrior(anchor, torch.zeros_like(w)))
    torch.testing.assert_close(disabled, unmodified, atol=0, rtol=0)


def test_directional_prior_source_target_satisfies_normal_equation_below_compensation_cap():
    rng = torch.Generator().manual_seed(36)
    clean = torch.randn(2, 32, generator=rng, dtype=torch.complex64)
    observed = 1.01 * clean
    prior = SpectralRadialPrior(.96 * clean, torch.tensor([[.8], [.35]]))
    sigma = torch.tensor([.2, .4])
    action = IdentityAction()
    center = source_prior_target(clean, observed, action, sigma, extra_prior=prior)
    result = weighted_map(action, observed, center, sigma, steps=2, initial=.9 * clean, extra_prior=prior)
    torch.testing.assert_close(result, clean, rtol=1e-5, atol=1e-6)

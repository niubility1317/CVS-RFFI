import pytest
import torch

from experiments.pamf_lora_main import unified_observation_precision as method


class IdentityAction:
    def __call__(self, value):
        return value

    adjoint = __call__


def test_colored_map_matches_dense_solution_with_nonuniform_variance():
    rng = torch.Generator().manual_seed(70)
    observed = torch.randn(1, 16, dtype=torch.complex128, generator=rng)
    prior = torch.randn_like(observed)*.5
    variance = torch.linspace(.1, .8, 16, dtype=torch.float64)[None]
    delta_gain = torch.linspace(-.55, .6, 16, dtype=torch.float64).exp()[None, None]-1

    def spectral_delta(value):
        return method.spectral_precision_delta(value, delta_gain)

    root_precision = variance.rsqrt()
    basis = torch.eye(16, dtype=observed.dtype)
    precision = (basis/variance + root_precision*spectral_delta(root_precision*basis)).T
    system = precision+basis/.3
    rhs = precision@observed[0]+prior[0]/.3
    expected = torch.linalg.solve(system, rhs)
    actual = method.weighted_map(IdentityAction(), observed, prior, variance, prior_variance=.3,
                                 steps=48, initial=observed, precision_delta=spectral_delta)
    torch.testing.assert_close(actual[0], expected, atol=1e-10, rtol=1e-10)


def test_unit_observation_precision_is_exact_with_a_warm_start():
    observed = torch.randn(2, 16, dtype=torch.complex64)
    prior = observed*.8+.1j
    action = IdentityAction()
    variance = torch.tensor([.15, .22])
    weights = observed.real.new_zeros(2, 1, 16)
    actual = method.weighted_map(action, observed, prior, variance, steps=2, initial=observed,
        precision_delta=lambda value: method.spectral_precision_delta(value, weights))
    expected = method.weighted_map(action, observed, prior, variance, steps=2, initial=observed)
    assert torch.equal(actual, expected)


@pytest.mark.parametrize(('length', 'dataset'), [(8192, 'lora'), (256, 'wisig')])
def test_observation_update_starts_at_the_original_native_anchor(length, dataset):
    raw = torch.randn(1, length, dtype=torch.complex64, generator=torch.Generator().manual_seed(64))
    parent = method.wave.UnifiedInheritedFusion()
    model = method.wave.UnifiedCorrectiveMAP(
        parent, 1 if dataset=='lora' else 2, update_factory=method.ObservationPrecisionUpdate)
    with torch.inference_mode():
        method.wave.parity_smoke(model, raw, dataset)


def test_source_noise_shape_penalizes_overweighting_a_residual_tone():
    residual = torch.ones(2, 256, dtype=torch.complex64)
    log_gain = torch.zeros(2, 1, 256, requires_grad=True)
    loss = method.relative_likelihood(residual, log_gain)
    loss.backward()
    assert (log_gain.grad[..., 0]>0).all()
    assert (log_gain.grad[..., 1:]<0).all()
    assert torch.isfinite(log_gain.grad).all()

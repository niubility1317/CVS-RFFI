import numpy as np
import pytest
from scipy.sparse import diags, eye

from experiments.pamf_lora_main.physical_inverse import ReplayAction
from experiments.pamf_lora_main.simulator_inversion import inverse_evidence, real_receive_matrix, stacked_iq, complex_iq
from experiments.pamf_lora_main.simulator_precision import (
    block_precision_matrix, iq_noise_precision, simulator_precision_readouts,
)


def test_weighted_normal_equation_matches_explicit_real_iq_covariance():
    rng = np.random.default_rng(152)
    n = 17
    phase = np.exp(1j * np.linspace(-.4, .9, n))
    action = ReplayAction(diags((.17j, 1., .18), (-2, 0, 1), shape=(n, n)), .77*phase, .13j*phase)
    raw = rng.normal(size=n) + 1j*rng.normal(size=n)
    variance = .3
    result, anisotropy = simulator_precision_readouts(action, raw, variance)
    assert anisotropy > 1.5
    a = real_receive_matrix(action).toarray()
    transform = real_receive_matrix(ReplayAction(eye(n), action.main, action.image)).toarray()
    c = transform @ transform.T
    w = np.trace(c) / len(c) * np.linalg.inv(c)
    np.testing.assert_allclose(block_precision_matrix(iq_noise_precision(action.main, action.image)).toarray(),
                               w, atol=2e-13)
    y = stacked_iq(raw)
    for name in ("full_precision", "full_discrepancy"):
        ridged = a.T @ w @ a + result[name].ridge * np.eye(len(y))
        expected = np.linalg.solve(ridged, a.T @ w @ y)
        np.testing.assert_allclose(result[name].wave, complex_iq(expected), atol=1e-7)
    assert abs(result["full_discrepancy"].residual - variance) <= abs(result["full_precision"].residual - variance)


@pytest.mark.parametrize("length", (256, 8192))
def test_reference_is_the_same_native_inversion_and_clean_is_shared(length):
    rng = np.random.default_rng(152)
    action = ReplayAction(eye(length, format="csr"), np.ones(length), np.zeros(length))
    raw = (rng.normal(size=length) + 1j*rng.normal(size=length)).astype(np.complex64)
    result, anisotropy = simulator_precision_readouts(action, raw, 0.)
    assert anisotropy == 1.
    previous = inverse_evidence(action, raw, 0.).front
    for option in result.values():
        assert option.wave.shape == raw.shape
        assert not option.outside
        np.testing.assert_array_equal(option.wave, previous)

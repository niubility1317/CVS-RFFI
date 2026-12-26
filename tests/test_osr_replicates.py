import numpy as np
import pytest
from experiments.osr import replicates as m


def test_timing_moments_constant_cfo_and_independent_fits():
    rng = np.random.default_rng(44)
    a, b = m.SPLITS
    assert not set(a).intersection(b)
    assert all(sum(i**k for i in a) == sum(i**k for i in b) for k in (1, 2))
    x = rng.normal(size=(5, 20))+1j*rng.normal(size=(5, 20))
    drift = np.linspace(-2.9, 2.9, 5)
    z = (np.tile(x, (1, 7))*np.exp(1j*drift[:, None]*np.arange(140)/20)).reshape(-1, 7, 20)
    original = m.replica(z, a)
    np.testing.assert_allclose(m.replica(z, b), original, atol=1e-10)
    z[:, b] = 0
    np.testing.assert_array_equal(m.replica(z, a), original)
    with pytest.raises(ValueError):
        m.replica(z, b)


def test_corrected_distance_is_an_average_of_split_inner_products():
    rng = np.random.default_rng(44)
    a = rng.normal(size=(7, 2, 13))
    b = rng.normal(size=(8, 2, 13))
    pooled, cross = m.distances(a, b)
    assert (cross <= pooled).all()
    x = a[:, None]-b
    y = a[:, None]-b[:, ::-1]
    oracle = .5*(x[:, :, 0]*x[:, :, 1]+y[:, :, 0]*y[:, :, 1]).sum(2)
    np.testing.assert_allclose(cross, oracle, atol=1e-12)
    np.testing.assert_allclose(m.distances(a[:, ::-1], b)[1], cross)
    opposite = np.array([[[1.], [-1.]]])
    assert m.distances(opposite, np.zeros_like(opposite))[1][0, 0] == -1


def test_both_arms_coincide_without_replica_variation():
    rng = np.random.default_rng(44)
    z = rng.normal(size=(31, 57, 320))
    z[:, -2:, 18:36] = z[:, -2:, :18]
    z[:, -2:, 54:72] = z[:, -2:, 36:54]
    v = m.evidence(z[:1], z[1:].reshape(6, 5, 57, 320))[0]
    np.testing.assert_allclose(v[..., :12], v[..., 12:], atol=1e-9)

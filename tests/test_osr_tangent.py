import numpy as np
import pytest

from experiments.osr import tangent as m


def as_iq(z):
    return np.stack((z.real, z.imag), axis=1)


def test_observation_boundaries_and_free_complex_gain():
    for delay in (0, 24):
        t = np.arange(256) - delay
        z = np.where(t < 200, m.ideal(t, False), m.ideal(t, True))
        x = as_iq(z[None])
        changes = (1.5-2.8j)*np.exp(1j*.0035*t)
        b = as_iq((z*changes)[None])
        b[:, :, :40+delay] = 107.
        b[:, :, 230+delay:] = 110.
        np.testing.assert_allclose(m.descriptors(x, delay), m.descriptors(b, delay), atol=1e-9)
        direct = m.observe(x, delay)
        np.testing.assert_allclose(direct[0], m.X[:, 5], atol=1e-10)
    with pytest.raises(ValueError):
        m.descriptors(np.zeros((1, 2, 256)), 0)


def test_synthetic_fir_and_weak_distortion():
    rng = np.random.default_rng(30)
    h = .08*(rng.normal(size=(20, 11))+1j*rng.normal(size=(20, 11)))
    h[:, 5] += 1
    y = h @ m.X.T
    _, _, err, c = m.decompose(y)
    np.testing.assert_allclose(err, 0, atol=1e-10)
    np.testing.assert_allclose(c, 0, atol=1e-10)
    for typ, basis in enumerate((m.X.conj(), m.CUBIC)):
        a = .002-.003j
        actual = m.decompose(y + a*(h @ basis.T))[-1]
        expected = np.zeros_like(actual)
        expected[:, typ] = a
        np.testing.assert_allclose(actual, expected, atol=.00025)


def test_reject_mixed_space_and_check_batch_independence():
    rng = np.random.default_rng(52)
    x = rng.normal(size=(3, 2, 256))
    z = m.descriptors(x, 24)
    np.testing.assert_allclose(z[0], m.descriptors(x[:1], 24)[0], atol=1e-10)
    with pytest.raises(ValueError):
        m.Membership.register(range(6), range(30), np.zeros((6, 5, 65, 320)),
                              params=dict(table=np.zeros((4, 175))), space=m.SPACE)

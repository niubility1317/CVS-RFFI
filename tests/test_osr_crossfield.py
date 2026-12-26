import numpy as np
import pytest

from experiments.osr import crossfield as m


def test_two_filters_commute_on_unseen_samples():
    rng = np.random.default_rng(38)
    short = rng.normal(size=20)+1j*rng.normal(size=20)
    tail = rng.normal(size=32)+1j*rng.normal(size=32)
    def through(h):
        return np.r_[sum(v*np.roll(short, i) for i, v in enumerate(h)),
                     np.convolve(tail, h)[4:32]][None]
    a = through([1, .3, .2j, -.15, .1j])
    b = through([1j, .2, .5, -.3j, .2])
    assert (m.residual(a, b, 1) > np.log(.01)).all()
    np.testing.assert_allclose(m.residual(a, b, 5), np.log(1e-6), atol=1e-7)
    # Change only samples outside the fit. The short score must stay identical.
    b[:, 20:] *= -1
    fit, test = np.exp(m.residual(a, b, 5)[0, 0])
    assert fit < 1.1e-6 and test > 1.99


def test_gain_symmetry_and_packet_independence():
    rng = np.random.default_rng(38)
    x = rng.normal(size=(7, 48))+1j*rng.normal(size=(7, 48))
    for taps in (1, 5):
        old = m.residual(x[:2], x[2:], taps)
        rev = m.residual(2j*x[2:], (.3-.7j)*x[:2], taps)
        np.testing.assert_allclose(old, rev.transpose(1, 0, 2), atol=1e-8)
        np.testing.assert_allclose(old[:1], m.residual(x[:1], x[2:], taps), atol=1e-9)


def test_support_and_test_intervals_do_not_overlap():
    x = np.random.default_rng(38).normal(size=(3, 2, 256))
    for d in (0, 24):
        a = m.fields(x, d)
        y = x.copy()
        y[:, :, 202+d:230+d] *= -1
        b = m.fields(y, d)
        np.testing.assert_array_equal(a[:, :20], b[:, :20])
        np.testing.assert_array_equal(a[:, 48:68], b[:, 48:68])
        np.testing.assert_array_equal(a[:, 20:48], -b[:, 20:48])
    with pytest.raises(ValueError):
        m.fields(np.zeros_like(x), 24)

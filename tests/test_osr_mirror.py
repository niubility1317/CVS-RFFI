import numpy as np
import pytest

from experiments.osr import mirror as m


def test_known_mirror_response_and_quadratic_channel_cancellation():
    k = m.BINS
    c = np.array([0., .05+.03j, -.06+.04j, .11j])[:, None, None]
    channel = np.exp(.2+.9j + (.05-1.4j)*k + (.012+.045j)*k**2)
    z = (1+c*(-1.)**k)*channel
    actual = m.project(z)
    r = ((1+c)/(1-c))**4
    oracle = np.stack((abs(r)**2-1, 2*r.real, 2*r.imag), -1)/(1+abs(r)**2)[..., None]
    np.testing.assert_allclose(actual, np.broadcast_to(oracle, actual.shape), atol=1e-12)
    # On a short training comb the same observation can also be a half-period echo.
    delay = np.exp(-2j*np.pi*k*10/20)
    np.testing.assert_allclose(m.project(channel*(1+c*delay)), actual, atol=1e-12)


def test_real_iq_order_frequency_and_timing():
    sequence = np.array([1, -1, 1, -1, -1, 1, -1, -1, 1, 1, 1, 1])*(1+1j)
    spectrum = np.zeros(20, complex)
    spectrum[np.r_[-6:0, 1:7]] = sequence
    base = np.fft.ifft(spectrum)
    image = .04+.03j
    x = base + image*base.conj()
    iq = np.resize(x, 256)*np.exp(1j*(.9+np.arange(256)*.093))
    inp = np.stack((iq.real, iq.imag))[None]
    for delay in (0, 24):
        v = m.features(inp, delay)[0, :18].reshape(2, 3, 3)
        np.testing.assert_allclose(v, m.project((1-1j*image*(-1.)**m.BINS)[None])[0], atol=1e-11)
    with pytest.raises(ValueError):
        m.features(inp*0, 24)


def test_reflection_swaps_odd_sign_and_leaves_even_part():
    rng = np.random.default_rng(45)
    z = rng.normal(size=(31, 57, 320))
    q, bank = z[:1], z[1:].reshape(6, 5, 57, 320)
    reference = m.evidence(q, bank)[0]
    q = q.copy()
    q[:, -2:, :18] = q[:, -2:, np.r_[9:18, :9]]
    changed = m.evidence(q, bank)[0]
    np.testing.assert_array_equal(reference[..., 12:], changed[..., 12:])
    assert np.max(abs(reference[..., :12]-changed[..., :12])) > 0.1

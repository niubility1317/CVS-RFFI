import numpy as np
import pytest
from experiments.osr import slope as m


def test_local_phase_direction_scaled_and_invariant_to_common_phase():
    rng = np.random.default_rng(43)
    k = m.spectral.ACTIVE
    base = np.exp(1j*rng.normal(size=12))
    for mode, coord in enumerate((abs(k), k)):
        phase = (m.T*2e-4 + m.Q*3e-5)[:, None]*coord
        x = base[None]*np.exp(1j*phase)
        expected = m.fit_time(m.trajectory(x[None]))
        actual = m.fit_time(m.trajectory((x*np.exp(1j*rng.normal(size=(7, 1)))*2.3)[None]))
        np.testing.assert_allclose(actual, expected, atol=1e-10)
        np.testing.assert_allclose(actual[0, mode, :2], [2e-4, 3e-5], rtol=2e-4)
        np.testing.assert_allclose(actual[0, 1-mode, :2], 0, atol=1e-10)


def test_static_frequency_selective_channel_with_cfo():
    rng = np.random.default_rng(43)
    packet = np.zeros((3, 2, 256))
    for delay in (0, 24):
        template = rng.normal(size=20)+1j*rng.normal(size=20)
        t = np.arange(140)
        received = np.tile(template, 7)*np.exp(1j*np.array([-.1, .02, .13])[:, None]*t)
        packet[:, :, 40+delay:180+delay] = np.stack((received.real, received.imag), 1)
        np.testing.assert_allclose(m.motion(packet, delay), 0, atol=1e-9)
    with pytest.raises(ValueError):
        m.motion(np.zeros_like(packet), 0)


def test_evidence_separates_control_and_signed_features():
    rng = np.random.default_rng(43)
    bank = rng.random((6, 5, m.DEPTH, 320))
    q = rng.random((3, m.DEPTH, 320))
    base = m.evidence(q, bank)[0]
    bank[:, :, -2:, 3:6] += 1
    changed = m.evidence(q[:1], bank[:, ::-1])[0]
    np.testing.assert_allclose(changed[..., :12], base[:1, :, :12])
    assert np.max(abs(changed[..., 12:]-base[:1, :, 12:])) > .1

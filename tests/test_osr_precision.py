import numpy as np
import pytest
from experiments.osr import precision as m


def sample():
    return (np.repeat([1, 3, 6], 432), np.tile(np.repeat([1, 2, 3], 144), 3),
            np.tile(np.repeat(np.arange(6), 24), 9))


def test_remove_device_and_receiver_offsets_keep_day_drift():
    rx, day, y = sample()
    rng = np.random.default_rng(34)
    x = rng.normal(size=(len(rx), 4))
    x[:, 1] += 4*(day-2)
    a, b = m.noise(x, rx, day, y)
    shift = (rx+11*y)[:, None]*np.arange(4)
    c, d = m.noise(x+shift, rx, day, y)
    np.testing.assert_allclose(a, c, atol=1e-10)
    np.testing.assert_allclose(b, d, atol=1e-10)
    assert b[1, 1] > 10*a[1, 1]
    assert np.linalg.norm(m.factor(b)[1]) < np.linalg.norm(m.factor(a)[1])


def test_reject_held_and_unbalanced_training():
    rx, day, y = sample()
    x = np.ones((len(rx), 3))
    with pytest.raises(ValueError):
        m.noise(x, np.where(rx == 1, 8, rx), day, y)
    y[0] = 5
    with pytest.raises(ValueError):
        m.noise(x, rx, day, y)
    with pytest.raises(ValueError):
        m.factor(np.zeros((2, 2)))


def test_factor_is_correct_metric_with_padded_dimensions():
    rng = np.random.default_rng(50)
    a = rng.normal(size=(7, 11))
    a[:, 8:] = 0
    cov = a.T @ a
    x = rng.normal(size=(10, 11))
    delta = x[:5] - x[5:]
    f = m.factor(cov)
    inverse = np.linalg.inv(np.eye(11) + 8*cov/cov.trace())
    np.testing.assert_allclose(((delta@f)**2).sum(1), ((delta@inverse)*delta).sum(1))


def test_only_within_template_scatter_is_used():
    rng = np.random.default_rng(34)
    q = rng.normal(size=(4, 87, 320))
    x = rng.normal(size=(6, 5, 87, 320))
    z, _ = m.measurements(q, x)
    assert z.shape == (4, 6, 282)
    for base, view in ((138, 8), (186, 55), (234, 71)):
        a = x[3, :, view]
        d = np.sum((q[2, view] - a)**2, axis=1)
        var = np.var(a, axis=0).sum()
        np.testing.assert_allclose(z[2, 3, base:base+3], [d.mean(), d.min(), d.mean()/(.03+var)])

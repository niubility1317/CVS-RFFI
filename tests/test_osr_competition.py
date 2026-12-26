import numpy as np
from experiments.osr import competition as m


def test_reference_grouping_with_real_pair_order():
    # Encode the probe, its packet offset and the template directly in a toy match.
    tx = np.repeat(np.arange(6), 48)
    h = 10000*tx[:, None]+100*(np.arange(288)%48)[:, None]+np.arange(6)
    rows = m.relative.training_pairs(h, np.zeros((288, 6, 47)), np.zeros((6, 6, 47)), tx)
    data = np.broadcast_to(rows, (24, *rows.shape)).reshape(-1, 2, 95)
    by_probe = m.group(data, False)[..., 0]
    by_template = m.group(data, True)[..., 0]
    np.testing.assert_array_equal(by_template[..., 0], by_probe[..., 0])
    p = by_probe[:, :, 0]
    assert np.all(by_probe[:, :, 1]//100 == p//100)
    assert np.all(by_template[:, :, 1]%10000 == p%10000)
    assert np.all(np.diff(by_template[..., 1], axis=1) > 0)
    assert np.all(np.diff(by_probe[..., 1], axis=1) > 0)
    np.testing.assert_array_equal(np.sort(by_probe[..., 1].ravel()), np.sort(by_template[..., 1].ravel()))


def test_competitive_loss_gradient_and_invariance_to_repeat():
    rng = np.random.default_rng(40)
    a = rng.normal(size=(100, 5, 2, 9))
    w = rng.normal(size=10)
    f, g = m.objective(w, a)
    for k, e in enumerate(np.eye(len(w))):
        h = 1e-5
        slope = (m.objective(w+h*e, a)[0]-m.objective(w-h*e, a)[0])/(2*h)
        assert abs(g[k]-slope) < 1e-8
    repeated, grad = m.objective(w, np.tile(a, (1, 3, 1, 1)))
    np.testing.assert_allclose(repeated, f)
    np.testing.assert_allclose(grad, g)
    extreme, grad = m.objective(w*1000, a)
    assert np.isfinite(extreme) and np.isfinite(grad).all()


def test_identical_rivals_reduce_to_balanced_logistic():
    d = np.array([[[[.5], [1.5]]]*5])
    result, _ = m.objective(np.array([1., 0.]), d)
    np.testing.assert_allclose(result, .5*(np.logaddexp(0, -.5)+np.logaddexp(0, 1.5))+.005)
    d[0, :, 1, 0] += np.arange(5)-2
    grouped, _ = m.objective(np.array([1., 0.]), d)
    assert grouped > m.objective(np.array([1., 0.]), d.reshape(5, 1, 2, 1))[0]

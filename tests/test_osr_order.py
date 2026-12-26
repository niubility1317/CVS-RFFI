import numpy as np
import pytest

from experiments.osr import order as m, admission


def test_balanced_exposure_and_valid_prefixes():
    for k in range(1, 5):
        counts = [6, 11, 16, 26][:k]
        n = counts[-1]
        a = m.arrangements(counts)
        assert (np.sort(a, axis=1) == np.arange(n)).all()
        assert (a[0, :6] == np.arange(6)).all()
        if n != 6:
            assert (a[1:n-5, :6] == np.arange(6)).all()
            assert (np.sort(a[1:n-5, 6:], axis=0) == np.arange(6, n)[:, None]).all()
            assert (np.sort(a[-n:], axis=0) == np.arange(n)[:, None]).all()


def test_cyclic_median_is_invariant_to_rotation():
    rng = np.random.default_rng(31)
    h = rng.normal(size=(5, 11, 11))
    q = rng.normal(size=(100, 11))
    for j in range(2):
        perm = np.roll(np.arange(11), 3*j)
        orders = m.arrangements([6, 11])
        cuts = m.fit_orders(h[:, perm][:, :, perm], [6, 11], orders)
        score = m.votes(q[:, perm], [6, 11], dict(orders_11=orders, boundary_11=cuts))
        if not j:
            expected = score[:, 2]
        else:
            np.testing.assert_allclose(expected, score[:, 2], atol=1e-10)


def test_no_lookahead_and_protected_reopening(tmp_path):
    rng = np.random.default_rng(31)
    data = rng.normal(size=(11, 5, 55, 320)).astype('f')
    params = dict(table=rng.normal(size=(4, 139))*.0001)
    a = m.Membership.register(range(6), range(30), data[:6], params=params, space=m.SPACE)
    b = m.Membership.register(range(6, 11), range(30, 55), data[6:], a, space=m.SPACE)
    assert 'orders_11' not in a.gate.params
    b.save(tmp_path/'b.npz')
    with pytest.raises(ValueError):
        admission.Membership.load(tmp_path/'b.npz')
    z = rng.normal(size=(500, 11))
    old = a.gate.margins(z[:, :6], z[:, :6])[:, -1] >= 0
    now = m.Membership.load(tmp_path/'b.npz').gate.margins(z, z)
    assert np.all((now[:, -1] < 0) | (now[:, -2] >= 0))
    assert np.all((now[:, -1] < 0) | old | (z[:, 6:].max(1) >= z[:, :6].max(1)))

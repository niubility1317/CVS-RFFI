import numpy as np
import pytest

from experiments.osr import endpoint as m, removal


def test_disjoint_and_overlapping_vary_by_template():
    # Columns 0 and 1 have disjoint and overlapping support scores, respectively.
    z = np.tile([[5., 4., 1.], [1., 2., 0.], [3., 0., 1.]], (5, 1))
    z[-3, 0] = 4.5
    z[-1, 1] = 4.75
    np.testing.assert_allclose(m.endpoints(z), [[4.5, 3., 3.75], [2., 4.75, 2.], [1., 1., 1.]])
    with pytest.raises(ValueError):
        m.endpoints(z[:-1])


def test_rechecks_preserve_earlier_statistics_and_require_new_winner(tmp_path):
    rng = np.random.default_rng(33)
    x = rng.normal(size=(11, 5, 55, 320)).astype('f')
    p = dict(table=rng.normal(size=(4, 139))*.0001)
    a = m.Membership.register(range(6), range(30), x[:6], params=p, space=m.SPACE)
    b = m.Membership.register(range(6, 11), range(30, 55), x[6:], a, space=m.SPACE)
    assert 'edges_11' not in a.gate.params
    b.save(tmp_path/'state.npz')
    with pytest.raises(ValueError):
        removal.Membership.load(tmp_path/'state.npz')
    gate = m.Membership.load(tmp_path/'state.npz').gate
    first, now = gate.params['edges_6'], gate.params['edges_11'][:6]
    np.testing.assert_allclose(first[:, 0], now[:, 0], atol=1e-9)
    assert (now[:, 1:] >= first[:, 1:] - 1e-9).all()
    z = rng.normal(size=(500, 11))
    prev = a.gate.margins(z[:, :6], z[:, :6])
    curr = gate.margins(z, z)
    assert np.all((curr[:, 5:] < 0) | (curr[:, 4:5] >= 0))
    assert np.all(curr[:, 7] >= curr[:, 5])
    new = (curr[:, 5:] >= 0) & (prev[:, 5:] < 0)
    assert not (new & (z[:, 6:].max(1) < z[:, :6].max(1))[:, None]).any()

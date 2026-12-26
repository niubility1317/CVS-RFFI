import numpy as np
import pytest

from experiments.osr import calendar, calibration as m


def test_reject_missing_rows_and_no_inverted_scores():
    a = np.zeros((4, 30, 6))
    pos = np.arange(30)[:, None] % 6 == np.arange(6)
    a[0] = np.where(pos, -1., 1.)
    a[3] = -a[0]
    assert m.fit(a, 0, False)[1] == 0.
    w = m.fit(a, 0, True)
    assert w[0] >= 0 and w[1] > 0.
    with pytest.raises(ValueError):
        m.fit(a[:, :-1], 0, True)
    a[0, 0, 0] = np.nan
    with pytest.raises(ValueError):
        m.fit(a, 0, True)


def test_prefix_invariance_and_single_row_reload(tmp_path):
    rng = np.random.default_rng(29)
    x = rng.normal(size=(11, 5, 65, 320)).astype('f')
    q = rng.normal(size=(2, 65, 320)).astype('f')
    p = dict(table=.0002*rng.normal(size=(4, 169)))
    a = m.Membership.register(range(6), range(30), x[:6], params=p, space=m.SPACE)
    snap = a.gate.params['coeff'].copy()
    b = m.Membership.register(range(6, 11), range(30, 55), x[6:], previous=a, space=m.SPACE)
    np.testing.assert_array_equal(a.gate.params['coeff'], snap)
    np.testing.assert_array_equal(b.gate.params['coeff'][:6], snap)
    first = a.scores(q, space=m.SPACE)[1].reshape(2, 4, 6)
    now = b.scores(q, space=m.SPACE)[1].reshape(2, 4, 11)
    np.testing.assert_allclose(now[:, :, :6], first, atol=1e-8)
    b.save(tmp_path/'b.npz')
    loaded = m.Membership.load(tmp_path/'b.npz')
    s = loaded.verify_one(q[1], space=m.SPACE)
    assert s == b.verify_one(q[1], space=m.SPACE)
    assert len({loaded.attach(s, v)['accepted'] for v in loaded.names}) == 1
    with pytest.raises(ValueError):
        calendar.Membership.load(tmp_path/'b.npz')

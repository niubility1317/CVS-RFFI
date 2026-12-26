from itertools import combinations
import numpy as np
import pytest

from experiments.osr import relative as m, admission


def test_four_anchor_subsets_reproduce_full_statistics():
    rng = np.random.default_rng(35)
    for k in (5, 6):
        a, b = rng.normal(size=(2, 7, k, 47))
        parts = [m.distances(a[:, subset], b[:, subset]) for subset in combinations(range(k), 4)]
        np.testing.assert_allclose(np.mean(parts, axis=0), m.distances(a, b))
        np.testing.assert_allclose(m.distances(a+3, b+3), m.distances(a, b))


def test_both_compared_devices_are_omitted_in_training():
    rng = np.random.default_rng(35)
    h = rng.normal(size=(6, 6))
    x = rng.normal(size=(6, 6, 47))
    s = rng.normal(size=(6, 6, 47))
    y = np.arange(6)
    a = m.training_pairs(h, x, s, y)
    x[0, :2] += 100
    s[:2, :2] -= 100
    b = m.training_pairs(h, x, s, y)
    np.testing.assert_array_equal(a[0], b[0])
    assert a.shape == (30, 2, 95)
    assert not np.array_equal(a[1], b[1])


def test_prefix_and_self_exclusion_and_reload(tmp_path):
    rng = np.random.default_rng(35)
    x = rng.normal(size=(11, 5, 55, 320)).astype('f')
    q = rng.normal(size=(3, 55, 320)).astype('f')
    params = dict(table=rng.normal(size=(4, 139))*1e-7)
    h, p, bank = m.observe(q, x, params['table'][0])
    old = m.match_features(h, p, bank)
    bank[3, 3] += 300
    p[:, 3] -= 300
    np.testing.assert_array_equal(old[:, 3], m.match_features(h, p, bank)[:, 3])
    a = m.Membership.register(range(6), range(30), x[:6], params=params, space=m.SPACE)
    b = m.Membership.register(range(6, 11), range(30, 55), x[6:], a, space=m.SPACE)
    before = a.scores(q, space=m.SPACE)[1].reshape(3, 4, 6)
    after = b.scores(q, space=m.SPACE)[1].reshape(3, 4, 11)
    np.testing.assert_allclose(before, after[:, :, :6], atol=1e-8)
    b.save(tmp_path/'state.npz')
    with pytest.raises(ValueError):
        admission.Membership.load(tmp_path/'state.npz')
    other = m.Membership.load(tmp_path/'state.npz')
    assert other.verify_one(q[0], space=m.SPACE) == b.verify_one(q[0], space=m.SPACE)

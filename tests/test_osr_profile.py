from itertools import combinations

import numpy as np
import pytest

from experiments.osr import relative, profile as m


def test_level_and_shape_are_the_exact_four_anchor_expectations():
    rng = np.random.default_rng(36)
    for k in (4, 5, 6):
        x, y = rng.normal(size=(2, 9, k, 47))
        direct = rng.normal(size=(9, 1))
        z = m.separate(np.column_stack([direct, relative.distances(x, y)]))
        np.testing.assert_array_equal(z[:, :1], direct)
        groups = [(x-y)[:, ix] for ix in combinations(range(k), 4)]
        np.testing.assert_allclose(z[:, 1:48], np.mean([v.mean(1)**2 for v in groups], axis=0))
        np.testing.assert_allclose(z[:, 48:], np.mean([v.var(1, ddof=1) for v in groups], axis=0))
        shift = rng.normal(size=(9, 1, 47))
        altered = m.separate(np.column_stack([direct, relative.distances(x+shift, y)]))
        assert np.max(abs(altered[:, 1:48]-z[:, 1:48])) > .1
        np.testing.assert_allclose(z[:, 48:], altered[:, 48:])


def test_control_matches_r35_and_rejects_its_prior_state(tmp_path):
    rng = np.random.default_rng(36)
    data = rng.normal(size=(6, 5, 55, 320)).astype('f')
    w = rng.normal(size=(4, 139))*1e-7
    prev = relative.Membership.register(range(6), range(30), data, params=dict(table=w), space=m.SPACE)
    now = m.Membership.register(range(6), range(30), data, params=dict(table=w[[0,3,1,2]]), space=m.SPACE)
    a = prev.scores(data[:, 0], space=m.SPACE)[0]
    b = now.scores(data[:, 0], space=m.SPACE)[0]
    np.testing.assert_allclose(a[:, [0,1,6,7]], b[:, :4], atol=1e-8)
    prev.save(tmp_path/'old.npz')
    with pytest.raises(ValueError):
        m.Membership.load(tmp_path/'old.npz')

import numpy as np
import pytest

from experiments.osr import conditional as base, signature as m


def test_no_cross_responses_reduces_to_the_coordinate_model():
    rng = np.random.default_rng(42)
    held = rng.normal(size=(5, 9, 9))
    h = rng.normal(size=(16, 9))
    bg = base.null_model(held)
    direct, full = m.directions(np.diag(np.arange(1, 10)), bg[2:])
    np.testing.assert_allclose(m.Signature.project(h, np.vstack((bg[:2], direct, full))),
                               base.residual(h, bg), atol=1e-10)
    np.testing.assert_allclose(np.diag(full @ np.linalg.inv(bg[2:]) @ full.T), 1.)


def test_anonymous_template_permutation_and_omission():
    rng = np.random.default_rng(42)
    held = rng.normal(size=(5, 8, 8))
    q = rng.normal(size=(13, 8))
    perm = rng.permutation(8)
    expected = m.Signature.project(q, m.Signature.fit(held))
    actual = m.Signature.project(q[:, perm], m.Signature.fit(held[:, perm][:, :, perm]))
    np.testing.assert_allclose(actual, expected[:, :, perm], atol=1e-10)
    y = np.full(len(q), 4)
    before = base.removed(held, q, y, m.Signature)
    held[:, :, 4] -= 80
    held[:, 4] += 1000
    q[:, 4] += 10
    np.testing.assert_array_equal(before, base.removed(held, q, y, m.Signature))


def test_distinct_registered_patterns_and_reject_old_state(tmp_path):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(11, 5, 55, 320)).astype('f')
    params = dict(table=rng.normal(size=(4, 139))*1e-6, tilt=np.array([[2., -2.], [1., -1.]]))
    state = m.Membership.register(range(6), range(30), x[:6], params=params, space=m.SPACE)
    next_state = m.Membership.register(range(6, 11), range(30, 55), x[6:], state, space=m.SPACE)
    p = tmp_path/'model.npz'
    next_state.save(p)
    with pytest.raises(ValueError):
        base.Membership.load(p)
    with pytest.raises(ValueError):
        base.Membership.register(range(6, 11), range(30, 55), x[6:], state, space=m.SPACE)
    recovered = m.Membership.load(p)
    v = recovered.verify_one(x[0, 0], space=m.SPACE)
    assert v['arm'] == m.PRIMARY and len(v['evidence']) == 11
    assert v == next_state.verify_one(x[0, 0], space=m.SPACE)

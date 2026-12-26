import numpy as np
import pytest

from experiments.osr import conditional as m


def test_negative_moments_ignore_identity_and_recover_partial_regression():
    rng = np.random.default_rng(41)
    h = rng.normal(size=(5, 11, 11))
    h += rng.normal(size=(5, 11, 1))
    model = m.null_model(h)
    h[:, np.arange(11), np.arange(11)] += 1e7
    np.testing.assert_array_equal(m.null_model(h), model)
    sample = rng.normal(size=(4, 11))
    std, partial = m.residual(sample, model)
    corr = np.linalg.inv(model[2:])
    for i in range(11):
        other = np.arange(11) != i
        b = np.linalg.solve(corr[other][:, other], corr[other, i])
        v = 1-b @ corr[other, i]
        np.testing.assert_allclose((std[:, i]-std[:, other] @ b)/np.sqrt(v), partial[:, i])
    with pytest.raises(ValueError):
        m.null_model(np.ones_like(h))


def test_omitted_identity_and_future_columns_are_invisible():
    rng = np.random.default_rng(41)
    h = rng.normal(size=(5, 6, 6))
    q = rng.normal(size=(4, 6))
    old = m.removed(h, q, np.array([2, 2, 9, 11]))
    assert np.isneginf(old[:, :2, 2]).all()
    np.testing.assert_allclose(old[:, 2:], m.residual(q[2:], m.null_model(h)))
    h[:, 2] += 100
    h[:, :, 2] -= 23
    q[:, 2] += 700
    np.testing.assert_array_equal(old[:, :2], m.removed(h, q, np.full(4, 2))[:, :2])


def test_replay_is_immutable_and_registration_roundtrips(tmp_path):
    rng = np.random.default_rng(41)
    bank = rng.normal(size=(16, 5, m.DEPTH, 320)).astype('f')
    q = rng.normal(size=(9, m.DEPTH, 320)).astype('f')
    params = dict(table=rng.normal(size=(4, 139))*1e-6, tilt=np.array([[2., -2.], [2., -2.]]))
    state = None
    for start, n in ((0, 6), (6, 11), (11, 16)):
        current = m.Membership.register(range(start, n), range(5*start, 5*n), bank[start:n],
                                        state, params if start == 0 else None, space=m.SPACE)
        path = tmp_path/f'state-{n}.npz'
        current.save(path)
        loaded = m.Membership.load(path)
        v = loaded.verify_one(q[0], space=m.SPACE)
        assert v == current.verify_one(q[0], space=m.SPACE)
        assert all(loaded.attach(v, i)['accepted'] == v['accepted'] for i in loaded.names)
        if state is not None:
            assert f'null_{n}' not in state.gate.params
            for name, value in state.gate.params.items():
                np.testing.assert_array_equal(value, loaded.gate.params[name])
            rule = loaded.gate.params[f'rule_{n}']
            assert np.all(rule[:, 6] <= rule[:, 5])
            assert np.all(rule[:, 3] == 5*start)
        state = loaded
    results, _ = state.scores(q, space=m.SPACE)
    np.testing.assert_allclose(results[:1], state.scores(q[:1], space=m.SPACE)[0], atol=1e-8)
    with pytest.raises(ValueError):
        m.relative.Membership.load(path)

import numpy as np
import pytest

from experiments.osr import removal as m, admission, order


def test_early_orders_have_equal_exposure_and_real_deletions():
    rng = np.random.default_rng(32)
    h = rng.normal(size=(35, 11))
    h[np.arange(35), np.arange(35) % 11] = -np.inf
    orders = np.stack([np.roll(np.arange(11), i) for i in range(11)])
    cuts = order.fit_orders(rng.normal(size=(55, 11)), [6, 11], orders)
    _, evidence = m.trial(h, [6, 11], dict(virtual_11=cuts))
    for row, values in zip(h, evidence):
        winner = 6 + row[6:].argmax()
        scores, effects = [], []
        for ix, c in zip(orders, cuts):
            if winner not in ix[:6]:
                continue
            z = row[None, ix].copy()
            s = admission.history(z, z, [6, 11], c)[0, 1]
            z[:, ix == winner] = -np.inf
            effects.append(s - admission.history(z, z, [6, 11], c)[0, 1])
            scores.append(s)
        assert len(scores) == 6
        np.testing.assert_allclose(values, [row[winner], np.median(scores), np.median(effects)])


def test_prefix_budget_and_reload(tmp_path):
    rng = np.random.default_rng(52)
    data = rng.normal(size=(11, 5, 55, 320)).astype('f')
    params = dict(table=rng.normal(size=(4, 139))*.0001)
    a = m.Membership.register(range(6), range(30), data[:6], params=params, space=m.SPACE)
    b = m.Membership.register(range(6, 11), range(30, 55), data[6:], a, space=m.SPACE)
    assert 'rule_11' not in a.gate.params
    rules = b.gate.params['rule_11']
    assert (rules[:, 4] == 1).all() and (rules[:, 5] <= 1).all()
    b.save(tmp_path/'b.npz')
    with pytest.raises(ValueError):
        order.Membership.load(tmp_path/'b.npz')
    z = rng.normal(size=(300, 11))
    now = m.Membership.load(tmp_path/'b.npz').gate.margins(z, z)
    old = a.gate.margins(z[:, :6], z[:, :6])
    assert np.all((now[:, 3:4] < 0) | (now[:, 4:] >= 0))
    assert np.all((now[:, 5:] < 0) | (now[:, 4:5] >= 0))
    assert np.all((now[:, 4:] < 0) | (old[:, 4:] >= 0) |
                  (z[:, 6:].max(1) >= z[:, :6].max(1))[:, None])
    with pytest.raises(ValueError):
        m.Membership.register(range(6, 8), range(30, 40), data[6:8], a, space=m.SPACE)

import numpy as np
import pytest

from experiments.osr.frames import State, feature, register


def sample(width, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(size=(4, 5, width))+1j*rng.normal(size=(4, 5, width))


@pytest.mark.parametrize('length', [256, 8192])
def test_invariant_to_gain_batch_and_phase(length):
    a = sample(length)[0]
    result = feature(a[:1])
    np.testing.assert_allclose(result, feature(a*(-2+3j))[:1], atol=1e-6)
    assert np.array_equal(feature(a[::-1])[-1], result[0])
    with pytest.raises(ValueError):
        feature(a*0)


def test_guard_budget_reload_and_identity_exclusion(tmp_path):
    a = sample(256)
    s = register([0,1], list(range(10)), a[:2])
    s.save(tmp_path/'prior.npz')
    old = State.load(tmp_path/'prior.npz')
    updated = register([2,3], list(range(10,20)), a[2:], old)
    probe = a[:2].reshape(10, -1)
    before = s.scores(feature(probe))
    after = updated.scores(feature(probe))
    assert not ((after[:, 3::4]>=0)&(before[:, 3::4]<0)).any()
    assert (after[:, 3::4] <= after[:, 2::4]).all()
    assert (after[:, ::4] >= before[:, ::4]-1e-11).all()
    assert updated.verify_one(probe[0])['accepted'] == (after[0, -1]>=0)
    with pytest.raises(ValueError):
        register([2,3], list(range(9,19)), a[2:], old)
    with pytest.raises(ValueError):
        register([2,3], list(range(10,20)), sample(8192)[2:], old)
    with pytest.raises(ValueError):
        updated.verify_one(sample(8192)[0,0])

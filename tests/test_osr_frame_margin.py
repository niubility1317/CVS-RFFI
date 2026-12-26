from experiments.osr import frames, frame_margin as m
import numpy as np
import pytest


def test_incremental_scores_leave_original_controls_unchanged(tmp_path):
    rng = np.random.default_rng(2)
    x = rng.normal(size=(8, 5, 256))+1j*rng.normal(size=(8, 5, 256))
    a = b = None
    f = frames.feature(x[:2, 0])
    for j in range(0, 8, 2):
        data = (list(range(j,j+2)), list(range(5*j, 5*(j+2))), x[j:j+2])
        a = frames.register(*data, a)
        b = m.register(*data, b)
        old = a.scores(f).reshape(2,3,4)[:, :, 2:]
        current = b.scores(f).reshape(2,3,4)
        np.testing.assert_array_equal(old,current[:, :, :2])
        assert (current[:, :, 1:]<=current[:, :, :1]).all()
        if j:
            assert (b.limits[-1, 1]>=0).all()
    file = tmp_path/'v2.npz'
    b.save(file)
    assert 'centers' not in np.load(file).files
    with pytest.raises(ValueError):
        frames.State.load(file)
    np.testing.assert_array_equal(b.scores(f),m.State.load(file).scores(f))


def test_advantage_removes_common_packet_energy():
    rng = np.random.default_rng(3)
    d = rng.random((7, 5, 3))
    np.testing.assert_allclose(m.advantage(d, 2), m.advantage(d+rng.random((7, 1, 3)), 2))

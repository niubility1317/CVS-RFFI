import numpy as np
import pytest
import torch

from experiments.osr import calendar as m, twins


def source():
    return (np.repeat([1, 3, 4, 6], 432), np.tile(np.repeat([1, 2, 3], 144), 4),
            np.tile(np.repeat(np.arange(6), 24), 12))


def test_only_identity_and_receiver_preserved_across_positive_pairs():
    rx, day, tx = source()
    seen = np.zeros((1728, 2), int)
    for ix, _, shift in m.schedule(rx, day, tx, 7, 2):
        seen[ix, shift-1] += 1
        x = torch.eye(144)
        # One permutation matrix column per physical packet, independently check all partners.
        for offset in (0, shift):
            mapping = np.roll(ix.reshape(4, 3, 6, 2)[:, :, :, ::-1], offset, axis=1).ravel()
            assert (mapping != ix).all() and (rx[mapping] == rx[ix]).all()
            assert (tx[mapping] == tx[ix]).all() and ((day[mapping] != day[ix]) == bool(offset)).all()
            # Each transmission has its own marker at the matching position.
            a = x
            b = torch.empty_like(a)
            b[np.searchsorted(np.sort(ix), mapping)] = a
            b = b[np.searchsorted(np.sort(ix), ix)]
            torch.testing.assert_close(m.pairs(a, b, offset), torch.eye(6).expand(24, -1, -1))
    assert (seen == 1).all()
    rx[0] = 8
    with pytest.raises(ValueError):
        next(m.schedule(rx, day, tx, 7, 2))


def test_trained_encoder_is_separate_and_query_independent(tmp_path, monkeypatch):
    monkeypatch.setenv('TORCHINDUCTOR_CACHE_DIR', str(tmp_path/'cache'))
    torch.set_num_threads(1)
    x = np.random.default_rng(81).normal(size=(2, 1728, 2, 256)).astype('f')
    r = m.train(x, *source(), 8, 1, tmp_path, 'cpu')
    assert r['exposure'] == [[1728, 0], [1728, 0]]
    with pytest.raises(ValueError):
        twins.Extract(tmp_path, 'cpu')
    extract = m.Extract(tmp_path, 'cpu')
    a = extract.representations(x[0, :3], x[1, :3])
    b = extract.representations(x[0, 2:3], x[1, 2:3])
    np.testing.assert_allclose(a[2], b[0], atol=1e-5)

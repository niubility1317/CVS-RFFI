import numpy as np
import pytest

from experiments.pamf_phase2_practical.milkr import scalr_orbit as alg
from experiments.pamf_phase2_practical import scalr_orbit_pilot as pilot
from tests.test_scalr_incremental import data, take
from tests.test_milkr_phase_orbit import fake_capture


def unit(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def test_block_matches_explicit_rotated_gram_and_reversing_one_coset():
    rng = np.random.default_rng(73)
    x = unit(rng.normal(size=(12, 3, 9)))
    p = rng.dirichlet(np.ones(6), len(x))
    labels = np.arange(12) % 6
    fit = alg.phase_fit(x, p, labels, .001)
    full = alg._block(x, x, fit.tau)
    pair = x[:, :2].reshape(24, 9)
    shared = np.repeat(x[:, 2], 2, axis=0)
    raw = .5 * (alg._kernel(pair, pair, fit.tau[0]) + alg._kernel(shared, shared, fit.tau[1]))
    transform = np.kron(np.eye(12), np.array([[1, 1], [1, -1]]) / 2)
    np.testing.assert_allclose(full, transform @ raw @ transform.T, atol=1e-14)
    q = unit(rng.normal(size=(7, 3, 9)))
    swapped = x.copy()
    swapped[::2, :2] = swapped[::2, 1::-1]
    other = alg.phase_fit(swapped, p, labels, .001)
    rev = q.copy()
    rev[1::2, :2] = rev[1::2, 1::-1]
    np.testing.assert_allclose(fit.outputs(q, p[:7]), other.outputs(rev, p[:7]), atol=1e-10)
    x[:, 1] = x[:, 0]
    no_delta = alg.phase_fit(x, p, labels, .001)
    a, b = no_delta.outputs(q, p[:7])
    np.testing.assert_allclose(a, b, atol=1e-10)


@pytest.mark.parametrize('k', [1, 5])
def test_append_exact_readout_identity_and_query_independence(k):
    f, y, ids, rule = data(k)
    rng = np.random.default_rng(90)
    x = unit(rng.normal(size=(len(y), 3, 64)))
    p = f['teacher_probs']
    def fit(a, b, previous=None, anchor=None):
        rows = slice(a*k, b*k)
        return alg.fit(take(f, rows), x[rows], p[rows], y[rows], ids[rows], rule, previous, anchor)
    base = fit(0, 6)
    first = fit(6, 8, base, base)
    last = fit(8, 10, first, base)
    direct = alg.phase_fit(x, p, y, rule['ridge'])
    for a, b in zip(direct.factors, last.phase.factors):
        np.testing.assert_allclose(a, b, atol=1e-11)
    assert np.array_equal(base.phase.factors[1], last.phase.factors[1][:12*k, :12*k])
    q, _, _, _ = data(1)
    whole = last.evaluate(q, x[:10], p[:10])
    single = last.evaluate(take(q, [4]), x[4:5], p[4:5])
    assert set(whole) == set(alg.arms(k, 4)) and len(whole) == (3 if k == 1 else 8)
    for name in whole:
        np.testing.assert_allclose(whole[name][4], single[name][0], atol=1e-11)
    if k == 5:
        for a, b in [('within','reference'), ('full','boundary')]:
            assert np.array_equal(whole[a].argmax(1)<6, whole[b].argmax(1)<6)
        for a, b in [('boundary','reference'), ('within','full')]:
            for keys in [slice(None,6), slice(6,None)]:
                assert np.array_equal(whole[a][:,keys].argmax(1), whole[b][:,keys].argmax(1))
    with pytest.raises(ValueError, match='Repeated'):
        fit(6, 8, base, base).reference.append(take(f, y>=8), y[y>=8], ids[:2*k])
    with pytest.raises(ValueError, match='Phase rows'):
        alg.fit(take(f,y<6), x[:1], p[y<6], y[y<6], ids[y<6], rule)


def test_extractor_retains_even_logits_using_original_eight_forwards(monkeypatch):
    calls = []
    def capture(reader, x):
        calls.append(len(x))
        return fake_capture(reader, x)
    monkeypatch.setattr(pilot.phase_orbit, 'capture', capture)
    iq = np.random.default_rng(0).normal(size=(5,2,256)).astype(np.float32)
    kw = dict(phase_eighths=True, return_phase_logits=True, batch=5, aggregate=pilot._moments)
    payload, all_logits = pilot.phase_orbit.extract(None, iq, 'cpu', all_phase_logits=True, **kw)
    assert all_logits.shape == (5,8,6) and calls == [5]*8
    _, old = pilot.phase_orbit.extract(None, iq, 'cpu', **kw)
    np.testing.assert_array_equal(old, all_logits[:, ::2])
    assert payload['odd_sig_views'].shape == (5,672)

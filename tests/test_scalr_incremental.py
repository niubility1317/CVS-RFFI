import numpy as np
import pytest
from experiments.pamf_phase2_practical.milkr import scalr_incremental as inc
from tests.test_milkr_adaptive_residual import example, fixed


def take(features, rows):
    return {k: v[rows] for k, v in features.items()}


def data(k=3):
    f = example(29, 10 * k)
    y = np.repeat(np.arange(10), k)
    ids = np.array([f'id{x}' for x in range(len(y))])
    return f, y, ids, dict(fixed(), ridge=.001)


@pytest.mark.parametrize('k', [1, 3])
def test_append_matches_batch_constrained_solve_and_does_not_change_B(k):
    f, y, ids, rule = data(k)
    def part(a, b):
        rows = slice(k * a, k * b)
        return take(f, rows), y[rows], ids[rows]
    b = inc.fit_B(*part(0, 6), fixed=rule)
    query = example(101, 7)
    before = b.evaluate(query)[0][0]
    c = b.append(*part(6, 8)).append(*part(8, 10))
    direct = b.append(*part(6, 10))
    assert np.array_equal(before, b.evaluate(query)[0][0])
    assert b.weights is c.weights and not c.weights.flags.writeable
    assert np.all(c.weights >= 0) and np.isclose(c.weights.sum(), 1)
    if k == 1:
        original = inc.r42.fit(*part(0, 6), fixed=rule)
        np.testing.assert_allclose(before, original.score(query), atol=1e-10)
    else:
        assert b.audit['folds'] == 3 and b.audit['objective_fit'] <= b.audit['objective_uniform'] + 1e-9
    bias = inc._prior(f['teacher_probs'], c.gate, 10)
    target = np.eye(10)[y]
    for old, e in zip(b.experts, c.experts):
        assert e.tau == old.tau and np.array_equal(old.factor, e.factor[:6*k, :6*k])
        gram = inc._pair(c.views, c.views, e.spec, e.tau)[0]
        A = np.block([[gram + e.spec[-1] * np.eye(len(y)), np.ones((len(y), 1))],
                      [np.ones((1, len(y))), np.zeros((1, 1))]])
        expected = np.linalg.solve(A, np.vstack([np.c_[target, target - bias], np.zeros((1, 20))]))
        np.testing.assert_allclose(np.vstack((e.alpha, e.intercept)), expected, atol=2e-9)
    scores = c.evaluate(query)[0][0]
    np.testing.assert_allclose(scores, direct.evaluate(query)[0][0], atol=1e-10)
    single = np.vstack([c.evaluate(take(query, [i]))[0][0] for i in range(7)])
    np.testing.assert_allclose(scores, single, atol=1e-10)
    projected = inc.preserve_old(scores, before)
    assert np.array_equal(projected[:, :6].argmax(1), before.argmax(1))
    assert np.array_equal(scores.argmax(1) < 6, projected.argmax(1) < 6)
    assert np.array_equal(projected[:, 6:], scores[:, 6:])


def test_registration_permutation_and_physical_protocol():
    f, y, ids, rule = data()
    b = inc.fit_B(take(f, y < 6), y[y < 6], ids[y < 6], fixed=rule)
    f2 = take(f, y >= 6)
    labels, new = y[y >= 6], ids[y >= 6]
    c = b.append(f2, labels, new)
    perm = np.array([2, 3, 1, 5, 0, 4, 9, 7, 8, 6])
    swapped = dict(f, teacher_probs=f['teacher_probs'][:, np.argsort(perm[:6])])
    other = inc.fit_B(take(swapped, y < 6), perm[y[y < 6]], ids[y < 6], fixed=rule)
    other = other.append(take(swapped, y >= 6), perm[labels], new)
    np.testing.assert_allclose(c.evaluate(f)[0][0], other.evaluate(swapped)[0][0][:, perm], atol=1e-7)
    with pytest.raises(ValueError, match='Repeated'):
        b.append(f2, labels, np.r_[ids[:1], new[1:]])
    with pytest.raises(ValueError, match='contiguous'):
        b.append(f2, labels - 1, new)
    with pytest.raises(ValueError, match='Unbalanced'):
        b.append(f2, np.r_[7, labels[1:]], new)
    with pytest.raises(ValueError, match='identities'):
        inc.fit_B(take(f, y < 6), y[y < 6], ['same'] * 18, fixed=rule)
    with pytest.raises(ValueError, match='old-head'):
        b.append(dict(f2, teacher_probs=f2['teacher_probs'][:, :-1]), labels, new)


def test_pilot_raw_only_and_nested_query_complements(tmp_path, monkeypatch):
    from experiments.pamf_phase2_practical import scalr_pilot as pilot
    from experiments.pamf_phase2_practical.io import read, write
    cfg = read(pilot.CONFIG)
    rx = '1-1'
    root = tmp_path / 'data'
    cap = root / pilot._capsule(cfg, rx)
    for folder in ('stage_rows', 'splits', 'support_labels'):
        (cap / folder).mkdir(parents=True)
    classes = [f'c{i}' for i in range(26)]
    fields = dict(capsule_id='data:P01:MIX01:1-1', protocol_schema='p2_min_v1',
                  phase2_data_status='VALIDATED_ONCE', receiver=rx)
    count = 26 * 7
    write(cap / 'manifest.json', dict(fields, storage='episodic-pool-complement-v1', received_count=count))
    write(root / 'contract.json', dict(classes=classes[:6]))
    iq = np.zeros((count, 2, 256), np.float32)
    iq[:, 0, 0] = np.arange(count)
    np.save(cap / 'received.npy', iq)
    np.save(cap / 'ids.npy', np.arange(count))
    for k in cfg['shots']:
        for n, sid in zip([0] + cfg['sessions'], cfg['receivers'][rx][str(k)]):
            reg = np.arange((n + 6) * 7, dtype=np.int32)[::-1]
            np.save(cap / 'stage_rows' / f'N{n:02d}.npy', reg)
            sup = np.arange(len(reg)).reshape(-1, 7)[:, :k].ravel()
            write(cap / 'splits' / (sid + '.json'), dict(fields, k=k, new_count=n, split_id=sid,
                  support_indices=sup.tolist(), query_count=len(reg)-len(sup), registered_classes=classes[:6+n]))
            np.save(cap / 'support_labels' / (sid + '.npy'), np.repeat(np.arange(n+6), k))
    bank = example(22, count)
    def mapped(reader, bridge, signal, columns, batch):
        return take(bank, signal[:, 0, 0].astype(int))
    monkeypatch.setattr(pilot, '_map', mapped)
    rt = dict(data_root=str(root), source_contract=str(root / 'contract.json'), batch_size=32, decision_batch=49)
    pilot._predict(cfg, rt, tmp_path, rx, (None, None, dict(fixed(), ridge=.001)))
    out = tmp_path / rx / 'predictions'
    assert read(out / 'complete.json')['rows'] == 22
    registered = {}
    for row in read(out / 'predictions.json')['rows']:
        assert row['input_path'] == 'S0Q0'
        with np.load(out / row['prediction']) as pred:
            idx = pred['query_indices']
            assert (idx % 7 >= row['k']).all()
            key = row['k'], row['input_path']
            if row['stage'] == 'B' and row['arm'] == 'joint':
                registered[key] = pred['predicted_indices']
            if row['arm'] == 'protected':
                assert np.array_equal(pred['old_restricted_indices'][idx < 42], registered[key])

    second = read(pilot.CONSTRAINED)
    pilot._predict(second, rt, tmp_path / 'second', rx, (None, None, dict(fixed(), ridge=.001)))
    folder = tmp_path / 'second' / rx / 'predictions'
    rows = read(folder / 'predictions.json')['rows']
    assert len(rows) == 9 and all(r['stage'] == 'C' and r['k'] == 5 for r in rows)
    for r in rows:
        if r['arm'] == 'bounded_protected':
            with np.load(folder / r['prediction']) as z:
                assert np.array_equal(z['old_restricted_indices'][z['query_indices'] < 42], registered[5, 'S0Q0'])
    for fit in read(folder / 'fits.json')[1:]:
        a = fit['audit']
        assert 0 <= a['step'] <= 1 and a['old_final'] <= a['old_limit'] + 1e-10


def test_old_error_budget_limits_harmful_direction_and_allows_beneficial_shift():
    from experiments.pamf_phase2_practical.milkr.scalr_constrained import bounded_step
    err = np.ones((30, 26))
    step = bounded_step(err, 2 * err)
    assert 0 < step < 1
    assert np.isclose((1 + 2 * step)**2, 1 + 1 / len(err))
    assert bounded_step(err, -err) == 1
    assert bounded_step(err, err * 0) == 1
    assert bounded_step(err * 0, err) == 0


def test_folded_readout_preserves_scores_without_training_factors():
    from experiments.pamf_phase2_practical.milkr.scalr_constrained import adapt
    from experiments.pamf_phase2_practical.milkr.scalr_readout import fold
    f, y, ids, rule = data()
    b = inc.fit_B(take(f, y < 6), y[y < 6], ids[y < 6], fixed=rule)
    c = b.append(take(f, y >= 6), y[y >= 6], ids[y >= 6])
    q = example(711, 13)
    for state in (b, c, adapt(c, b)):
        readout = fold(state)
        assert len(readout.kernels) == 4
        np.testing.assert_allclose(readout.score(q), state.evaluate(q)[0][0], atol=1e-10)
        assert all(not a.flags.writeable for _, _, a in readout.kernels)

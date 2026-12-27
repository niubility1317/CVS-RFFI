"""Exact random-gallery decomposition over completed per-identity verifier scores."""
import csv
from math import comb
import sys

import numpy as np


def decompose(known, fixed, y, sizes):
    """All galleries contain the positive identity y. The rest are uniform without replacement."""
    n = known.shape[1]
    if not (np.isfinite(known).all() and np.isfinite(fixed).all()):
        raise ValueError('Invalid score')
    # Continuous comparisons. Detect ties instead of assigning ownership by column order.
    a, b = known[:, None, :], fixed[None, :, :]
    high = np.maximum(a, b)
    order = np.argsort(-high, axis=2)
    if (np.any(a == b) or np.any(np.diff(np.take_along_axis(high, order, axis=2), axis=2) == 0)
            or np.any(a[:, :, y, None] == b)):
        raise ValueError('Tied evidence requires a tie-aware attribution')
    row = np.arange(n)
    win = np.take_along_axis(a > b, order, axis=2)
    pos = order == y
    # r columns preceding y, or outranking the positive's own score on the unknown alone.
    r = pos.argmax(2)
    u = (b > a[:, :, y, None]).sum(2)
    own_win = (a[:, :, y] > b[:, :, y])
    good = np.bincount(r[own_win], minlength=n)
    surviving = np.bincount(u[own_win], minlength=n)
    rescued = (win & (row < r[:, :, None])).sum((0, 1))
    total = len(known)*len(fixed)
    def choose(m, k):
        return comb(m, k) if 0 <= k <= m else 0
    for k in sizes:
        denominator = comb(n-1, k-1)*total
        own = np.array([choose(n-1-j, k-1) for j in range(n)], dtype=float)
        other = np.array([choose(n-2-j, k-2) for j in range(n)], dtype=float)
        # y is always present. A different winner must occur before y in the ranking.
        correct = good @ own / denominator
        false_match = rescued @ other / denominator
        true_vs_max = surviving @ own / denominator
        yield np.array([correct+false_match, correct, false_match, true_vs_max])


def main(config):
    from experiments.pamf_phase2_practical.io import read
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from experiments.osr.score import methods, verify_predictions
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, _ = verify_predictions(root, cfg)
    arms, _ = methods(cfg)
    n = cfg['stages'][-1]
    with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
        assert np.array_equal(ids, f['ids']) and list(f['arms']) == list(arms)
        evidence = f['evidence'].reshape(len(ids), 4, n)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r['y'] for r in truth['queries']}
    assert len(index) == len(ids) == 1728 and set(index) == set(ids)
    y = np.array([index[i] for i in ids])
    assert n == 26 and np.array_equal(np.bincount(y), np.full(36, 48))
    sizes = (1, 2, 6, 11, 16, 26)
    writer = csv.writer(sys.stdout, lineterminator='\n')
    writer.writerow(['matcher', 'cohort', 'devices', 'gallery', 'max_auc', 'win_true',
                     'win_other', 'true_vs_max'])
    for j, name in enumerate(arms[:4:2]+arms[5::2] if cfg['verifier']=='compact_bank' else arms[::2]):
        scores = evidence[:, j]
        fixed = scores[y >= n]
        parts = np.array([list(decompose(scores[y == i], fixed, i, sizes)) for i in range(n)])
        for tag, lo, hi in (('all', 0, n), ('base', 0, 6), ('previous', 6, 16), ('new', 16, n)):
            rows = parts[lo:hi].mean(0)
            p = scores[(y >= lo) & (y < hi)].max(1)
            v = fixed.max(1)
            np.testing.assert_allclose(rows[-1, 0], (p[:, None] > v).mean(), atol=1e-12)
            assert (np.diff(rows[:, 3]) <= 1e-12).all()
            for k, row in zip(sizes, rows):
                writer.writerow([name, tag, hi-lo, k, *row])


if __name__ == '__main__':
    main(sys.argv[1])

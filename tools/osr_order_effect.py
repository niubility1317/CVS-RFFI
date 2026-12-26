"""Measure fixed-TX verification under each possible circular enrollment position."""
import csv
import sys

import numpy as np
from scipy.stats import rankdata
from experiments.osr import admission, order
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, paths = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    labels = {row['id']: row['y'] for row in truth['queries']}
    assert len(labels) == len(ids) == 1728 and set(ids) == set(labels)
    y = np.array([labels[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    n = cfg['stages'][-1]
    pred, decisions = paths['dura', n]
    g = order.Membership.load(root/'osr'/f'state-{n}.npz').gate
    with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
        assert np.array_equal(ids, f['ids'])
        h = f['evidence'][:, n:]
    perms = g.params[f'orders_{n}'][-n:]
    cuts = g.params[f'boundary_{n}'][-n:]
    scores = np.stack([admission.history(h[:, p], h[:, p], g.counts, c)[:, 1]
                       for p, c in zip(perms, cuts, strict=True)])
    assert np.array_equal((np.median(scores, axis=0) >= 0) & (decisions[:, 2] >= 0),
                          decisions[:, order.ARMS.index('rotate_all')] >= 0)
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['tx', 'cohort', 'position', 'virtual_cohort', 'accept', 'correct', 'unknown_reject', 'auc'])
    for i in range(n):
        m = y == i
        positions = (perms == i).argmax(1)
        assert len(set(positions)) == n
        for step, pos in enumerate(positions):
            s = scores[step]
            a, b = s[m], s[y >= n]
            auc = (rankdata(np.r_[a, b])[:len(a)].mean() - (len(a)+1)/2) / len(b)
            w.writerow([truth['roster'][i], min(k for k in g.counts if k > i), pos+1,
                        min(k for k in g.counts if k > pos), (a >= 0).mean(),
                        ((a >= 0) & (pred[m] == i)).mean(), (b < 0).mean(), auc])


if __name__ == '__main__':
    main(sys.argv[1])

"""Local truth-side transmitter verification across disjoint transmissions in RX8."""
import csv
from pathlib import Path
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.osr.held_score import load


def report(root, truth, dest):
    data = load(root)
    with np.load(truth, allow_pickle=False) as t:
        pick = (t['rx_i'] == 8) & (t['day_i'] != 1)
        lookup = {i: (tx, day) for i, tx, day in zip(t['ids'][pick], t['tx'][pick], t['day_i'][pick])}
    rows = []
    for role in ('known', 'novel'):
        ids = data['paired', role]['ids']
        with np.load(root / 'source-paired' / (role+'-embeddings.npz'), allow_pickle=False) as a:
            assert np.array_equal(ids, a['ids'])
            z = a['z'].reshape(len(ids), 2, 5, 48).astype(float)
        if role == 'known':
            # Train_exposure.sample iterates day, TX, then 24 transmissions. See train_fusion.check.
            tx = np.tile(np.repeat(np.arange(6), 24), 2)
            day = np.repeat([2, 3], 144)
        else:
            assert set(ids) == set(lookup) and len(ids) == 420
            tx, day = map(np.asarray, zip(*(lookup[i] for i in ids)))
        same = np.equal.outer(tx, tx)
        within = np.equal.outer(day, day)
        upper = np.triu(np.ones_like(same), 1)
        for j, network in enumerate(('same_day', 'cross_day')):
            x = z[:, j]
            paired = (x[:, 0] @ x[:, 3].T + x[:, 1] @ x[:, 2].T) / 2
            for view, score in [('mean', x[:, 4] @ x[:, 4].T), ('complement', (paired + paired.T)/2)]:
                for name, mask in [('same', within), ('cross', ~within)]:
                    for unit in ['all', *np.unique(tx)]:
                        selected = upper & mask
                        if unit != 'all':
                            selected &= (tx == unit)[:, None] | (tx == unit)[None, :]
                        a, b = score[selected & same], score[selected & ~same]
                        assert len(a) and len(b) and np.isfinite(np.r_[a, b]).all()
                        ranks = rankdata(np.r_[a, b])
                        auc = (ranks[:len(a)].mean() - (len(a)+1)/2) / len(b)
                        rows.append(dict(role=role, network=network, view=view, days=name, unit=unit,
                                         positive=len(a), negative=len(b), mean_positive=a.mean(),
                                         mean_negative=b.mean(), auc=auc))
    with dest.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator='\n')
        w.writeheader()
        w.writerows(rows)


if __name__ == '__main__':
    report(*map(Path, sys.argv[1:]))

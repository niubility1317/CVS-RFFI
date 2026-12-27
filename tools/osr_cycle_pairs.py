"""Cross-day WiSig cycle contrast on source RX8, after all blind predictions."""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.osr.held_score import load


def compare(x, tx, day):
    same = tx[:, None] == tx
    pairs = np.triu(day[:, None] != day)
    for j, path in enumerate(('raw', 'dura')):
        lag = x[:, j, :2]
        for name, z in [('modulus', np.linalg.norm(lag, axis=1, keepdims=True)),
                        ('complex_lag', lag), ('magnitude', x[:, j, 2:22]),
                        ('curvature', x[:, j, 22:62])]:
            d = ((z[:, None]-z)**2).sum(-1)
            for u in ['all', *np.unique(tx)]:
                mask = pairs if u == 'all' else pairs & ((tx[:, None] == u) | (tx == u))
                t, f = d[mask & same], d[mask & ~same]
                assert len(t) and len(f) and np.isfinite(np.r_[t, f]).all()
                auc = (rankdata(-np.r_[t, f])[:len(t)].mean()-(len(t)+1)/2)/len(f)
                yield (path, name, u, len(t), len(f), t.mean(), f.mean(), auc)


def report(root, truth, output):
    data = load(root)
    with np.load(truth, allow_pickle=False) as meta:
        k = (meta['rx_i']==8) & (meta['day_i']!=1)
        mapping = {i: (t, d) for i, t, d in zip(meta['ids'][k], meta['tx'][k], meta['day_i'][k])}
    rows = []
    for role in ['known', 'novel']:
        ids = data['paired', role]['ids']
        with np.load(root/'source-paired'/(role+'-cycles.npz'), allow_pickle=False) as f:
            assert np.array_equal(ids, f['ids']) and f['z'].shape==(len(ids), 2, 62)
            x = f['z'].astype(float)
        if role == 'known':
            # train_exposure.sample iterates day, TX, then 24 packets per class.
            tx = np.tile(np.repeat(np.arange(6), 24), 2)
            day = np.repeat([2, 3], 144)
        else:
            assert set(ids)==set(mapping) and len(mapping)==420
            tx, day = map(np.asarray, zip(*(mapping[i] for i in ids)))
        assert set(day)=={2, 3}
        rows.extend((role, *row) for row in compare(x, tx, day))
    with output.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('role','path','method','unit','same_pairs','other_pairs',
                         'same_distance','other_distance','auc'))
        writer.writerows(rows)


if __name__ == '__main__':
    report(*map(Path, sys.argv[1:]))

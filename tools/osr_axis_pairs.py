"""Cross-day WiSig centered cosine comparison on source RX8, after all blind predictions."""
from pathlib import Path
import csv
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.osr.held_score import load
from experiments.osr.axis_transfer import similarity


def compare(x, tx, day, panel):
    same = tx[:, None] == tx
    pairs = np.triu(day[:, None] != day)
    scores = similarity(x, x, panel).reshape(len(x), len(x), 2, 2, 6)
    for j, path in enumerate(('raw', 'dura')):
        for k, name in enumerate(('center','reliable')):
            d = 1-scores[:,:,k,j].mean(2)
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
    with np.load(root/'source-paired/support-native.npz', allow_pickle=False) as ref:
        panel = ref['z'].reshape(6, 5, 16, 320).astype(float)
    rows = []
    for role in ['known', 'novel']:
        ids = data['paired', role]['ids']
        with np.load(root/'source-paired'/(role+'-native.npz'), allow_pickle=False) as f:
            assert np.array_equal(ids, f['ids']) and f['z'].shape==(len(ids), 16, 320)
            x = f['z'].astype(float)
        if role == 'known':
            # train_exposure.sample iterates day, TX, then 24 packets per class.
            tx = np.tile(np.repeat(np.arange(6), 24), 2)
            day = np.repeat([2, 3], 144)
        else:
            assert set(ids)==set(mapping) and len(mapping)==420
            tx, day = map(np.asarray, zip(*(mapping[i] for i in ids)))
        assert set(day)=={2, 3}
        rows.extend((role, *row) for row in compare(x, tx, day, panel))
    with output.open('x', encoding='utf-8-sig', newline='') as stream:
        writer = csv.writer(stream, lineterminator='\n')
        writer.writerow(('role','path','method','unit','same_pairs','other_pairs',
                         'same_distance','other_distance','auc'))
        writer.writerows(rows)


if __name__ == '__main__':
    report(*map(Path, sys.argv[1:]))

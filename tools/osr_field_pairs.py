"""Inspect within-day physical discrimination from a frozen r38 registration state."""
import argparse
import csv
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from experiments.osr import crossfield


def measure(state):
    count = len(state.names)*5
    f = state.gate.x.reshape(count, crossfield.DEPTH, 320)
    i, j = np.triu_indices(count, 1)
    same = i//5 == j//5
    tx = np.arange(count)//5
    same_device = tx[:, None] == tx[None]
    for p, name in enumerate(('raw', 'dura')):
        z = f[:, 55+p]
        a = z[:, :48].astype(float) + 1j*z[:, 48:96].astype(float)
        for k in (1, 5):
            value = np.exp(crossfield.residual(a, a, k))-1e-6
            for h, field in enumerate(('fit', 'held')):
                err = value[:, :, h]
                np.testing.assert_allclose(err, err.T, atol=1e-5)
                x, y = err[i[same], j[same]], err[i[~same], j[~same]]
                auc = (rankdata(-np.r_[x, y])[:len(x)].mean()-(len(x)+1)/2)/len(y)
                pos = err[same_device & ~np.eye(count, dtype=bool)].reshape(count, 4, 1)
                neg = err[~same_device].reshape(count, 1, count-5)
                within = np.mean((pos < neg)+.5*(pos == neg))
                yield name, k, field, len(x), len(y), np.median(x), np.median(y), auc, within


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('state', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    rows = list(measure(crossfield.Membership.load(args.state)))
    with args.output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        writer.writerow(('path', 'taps', 'field', 'same_pairs', 'different_pairs', 'same_median',
                         'different_median', 'auc', 'within_probe_auc'))
        writer.writerows(rows)

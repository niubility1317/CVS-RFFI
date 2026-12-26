"""Single-packet slope repeatability, restricted to five enrollment records per device."""
import argparse
import csv
from pathlib import Path

import numpy as np
from experiments.osr import slope


def rows(x):
    n = len(x)
    values = []
    for j in range(5):
        z, _ = slope.evidence(x[:, j], np.delete(x, j, axis=1))
        values.append(z.reshape(n, n, 2, 2, 3, 2)[..., 0])
    error = np.stack(values)
    own = error[:, np.arange(n), np.arange(n)]
    other = error[:, ~np.eye(n, dtype=bool)].reshape(5, n, n-1, 2, 2, 3)
    for i, arm in enumerate(('even', 'signed')):
        for j, side in enumerate(('raw', 'dura')):
            for b, kind in enumerate(('linear', 'quadratic', 'dispersion')):
                pos = own[:, :, i, j, b, None]
                neg = other[:, :, :, i, j, b]
                correct = (pos < neg) + .5*(pos == neg)
                yield (n, arm, side, kind, np.median(pos), np.median(neg),
                       correct.mean(), (pos < neg.min(axis=2, keepdims=True)).mean())


def sensitivity(x):
    """Apparent timing slope only. This conversion assumes a pure time-scale error."""
    for j, side in enumerate(('raw', 'dura')):
        scale = 1e6/(2*np.pi)
        beta = scale*x[:, :, 55+j, 3].astype(float)
        error = scale*np.sqrt(x[:, :, 55+j, 5].astype(float)/28.)
        within = beta.var(axis=1, ddof=1).mean()
        between = beta.mean(axis=1).var(ddof=1)
        yield (len(x), side, np.median(abs(beta)), np.median(error), np.sqrt(within),
               np.sqrt(between), between-within/5., np.mean(abs(beta) > 2*error))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('states', type=Path)
    p.add_argument('output', type=Path)
    p.add_argument('--diagnostic', action='store_true')
    args = p.parse_args()
    data = []
    for count in (6, 11, 16, 26):
        model = slope.Membership.load(args.states / f'state-{count}.npz')
        assert len(model.names) == count
        data.extend(sensitivity(model.gate.x) if args.diagnostic else rows(model.gate.x))
    with args.output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        if args.diagnostic:
            writer.writerow(('n', 'side', 'median_abs_ppm', 'median_nominal_se_ppm',
                             'within_sd_ppm', 'means_sd_ppm', 'excess_variance_ppm2', 'above_2se'))
        else:
            writer.writerow(('n', 'direction', 'side', 'component', 'positive', 'negative',
                         'within_probe_auc', 'strict_top_one'))
        writer.writerows(data)

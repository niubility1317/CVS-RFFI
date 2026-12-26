"""Enrollment-only checks on bias correction and its influence on within-packet matching."""
import argparse
import csv
from pathlib import Path

import numpy as np

from experiments.osr import replicates as m


def compare(values, matched=False):
    n = len(values)
    pair = np.triu_indices(n*5, 1)
    same = pair[0]//5 == pair[1]//5
    flat = values.reshape(n*5, 2, -1)
    naive, cross = m.distances(flat, flat)
    delta = .25*((flat[:, 0]-flat[:, 1])**2).sum(1)
    np.testing.assert_allclose(naive-cross, delta[:, None]+delta, atol=1e-10)
    if matched:
        # (a_i-a_j) dot (b_i-b_j) cancels a common vector offset in either replica.
        diff = flat[:, 0]-flat[:, 1]
        same_split = cross + .5*(diff @ diff.T)
        ab = flat[:, 0] @ flat[:, 1].T
        np.testing.assert_allclose(same_split, ab.diagonal()[:, None]+ab.diagonal()-ab-ab.T,
                                   atol=1e-11)
    for d in ((same_split,) if matched else (naive, cross)):
        pairs = d[pair]
        own = pairs[same]
        other = pairs[~same]
        tensor = d.reshape(n, 5, n, 5)
        folds = np.stack([np.delete(tensor[:, k], k, axis=2).mean(-1) for k in range(5)])
        positive = folds.diagonal(axis1=1, axis2=2)
        negative = folds[:, ~np.eye(n, dtype=bool)].reshape(5, n, n-1)
        relative = (positive[:, :, None] < negative)+.5*(positive[:, :, None] == negative)
        yield (None if matched else np.median(delta), len(own), len(other), np.median(own), np.median(other),
               np.mean(own < 0), np.mean(other < 0), relative.mean(),
               (positive < negative.min(2)).mean())


def rows(x, matched=False):
    for path, pos in (('raw', -2), ('dura', -1)):
        signals = x[:, :, pos].reshape(-1, 320)
        for name, v in zip(('power', 'projector', 'edge'), m.blocks(signals)):
            pair = compare(v.reshape(len(x), 5, 2, -1), matched)
            arms = ('matched',) if matched else ('pooled', 'replicate')
            for method, measure in zip(arms, pair, strict=True):
                yield (len(x), path, name, method, *measure)


def moments(flat):
    a, b = flat[:, 0], flat[:, 1]
    n = len(flat)
    diff = a-b
    offset = np.sum(diff.mean(0)**2)
    noise = np.mean(np.sum(diff**2, axis=1))
    cross_cov = ((a-a.mean(0))*(b-b.mean(0))).sum()/(n-1)
    var_diff = diff.var(0, ddof=1).sum()
    pooled, corrected = m.distances(flat, flat)
    pair = np.triu_indices(n, 1)
    p, c = pooled[pair].mean(), corrected[pair].mean()
    np.testing.assert_allclose(p, 2*flat.mean(1).var(0, ddof=1).sum(), atol=1e-12)
    np.testing.assert_allclose(c, p-noise/2, atol=1e-12)
    np.testing.assert_allclose(c, 2*cross_cov+var_diff/(2*n)-offset/2, atol=1e-12)
    return (n, p, c, noise/2, offset/noise if noise > 0 else None,
            offset/2, 2*cross_cov, var_diff/(2*n))


def breakdown(x):
    for path, pos in (('raw', -2), ('dura', -1)):
        signals = x[:, :, pos].reshape(-1, 320)
        for name, v in zip(('power', 'projector', 'edge'), m.blocks(signals)):
            yield (len(x), path, name, *moments(v))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('states', type=Path)
    p.add_argument('output', type=Path)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--diagnostic', action='store_true')
    group.add_argument('--matched', action='store_true')
    args = p.parse_args()
    data = []
    for n in (6, 11, 16, 26):
        model = m.Membership.load(args.states / f'state-{n}.npz')
        assert len(model.names) == n
        x = model.gate.x
        data.extend(breakdown(x) if args.diagnostic else rows(x, args.matched))
    with args.output.open('x', encoding='utf-8-sig', newline='') as f:
        writer = csv.writer(f, lineterminator='\n')
        header = ('n', 'path', 'component', 'arm', 'median_correction', 'same_pairs',
                  'different_pairs', 'same_median', 'different_median', 'negative_same',
                  'negative_different', 'within_probe_auc', 'strict_top_one')
        if args.diagnostic:
            header = ('n', 'path', 'component', 'packets', 'mean_d0', 'mean_d1', 'mean_subtraction',
                      'offset_share', 'half_offset', 'twice_trace_cross_cov', 'finite_sample_term')
        writer.writerow(header)
        writer.writerows(data)

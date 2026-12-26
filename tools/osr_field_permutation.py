"""Test paired-field information within registration only. Never open query outputs."""
import argparse
import csv
from itertools import permutations
from pathlib import Path

import numpy as np

from experiments.osr import support_transfer as m


def register_phase(short):
    # Remove independent per-packet phases *before* shuffling. This uses only supports.
    u = np.linalg.svd(short, full_matrices=False)[0][..., 0]
    return np.exp(-1j*np.angle(u))[:, :, None]


def diagnose(state):
    x = state.gate.x
    n = len(x)
    derangements = [list(p) for p in permutations(range(4))
                    if all(i != j for i, j in enumerate(p))]
    for path, layer in [('raw', -2), ('dura', -1)]:
        records = {}
        for k in range(5):
            q = m.unpack(x[:, k, layer])
            a, b = m.unpack(np.delete(x[:, :, layer], k, axis=1))
            phase = register_phase(a)
            for tag, bank, selection in (
                ('paired', (a, b), [list(range(4))]),
                ('shuffled', (a, b), derangements),
                ('aligned_shuffled', (a*phase, b*phase), derangements)
            ):
                for ix in selection:
                    by_field = (bank[0], bank[1][:, ix])
                    for j, target in enumerate(('short', 'long')):
                        ref = by_field[j]
                        same = m.weights(q[j], ref)
                        own = m.compare(q[j], ref, same)[..., 0]
                        if tag == 'paired':
                            records.setdefault((target, 'own'), []).append(own)
                        else:
                            control = records[target, 'own'][-1]
                            np.testing.assert_allclose(control, own, atol=1e-7)
                        weights = m.weights(q[1-j], by_field[1-j])
                        res = m.compare(q[j], ref, weights)[..., 0]
                        records.setdefault((target, tag), []).append(res)
        for (target, tag), trials in records.items():
            z = np.exp(np.array(trials))-1e-6
            positive = z.diagonal(axis1=1, axis2=2)
            negative = z[:, ~np.eye(n, dtype=bool)].reshape(len(z), n, n-1)
            wins = (positive[:, :, None] < negative)+.5*(positive[:, :, None] == negative)
            ranks = 1+(negative < positive[:, :, None]).sum(2)
            yield (path, target, tag, n, len(z)//5, np.median(positive), np.median(negative),
                   wins.mean(), np.mean(ranks == 1))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('state', type=Path)
    p.add_argument('output', type=Path)
    args = p.parse_args()
    rows = list(diagnose(m.Membership.load(args.state)))
    with args.output.open('x', encoding='utf-8-sig', newline='') as f:
        w = csv.writer(f, lineterminator='\n')
        w.writerow(('path', 'predicted', 'method', 'n', 'permutations', 'same_median',
                    'other_median', 'within_probe_auc', 'rank1'))
        w.writerows(rows)

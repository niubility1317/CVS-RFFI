"""Delete one transmitter from a finished scene and recompute class-balanced AUC contrasts."""
import csv
import sys

import numpy as np

from experiments.osr.score import verify_predictions, methods
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.pamf_phase2_practical.io import read


def cells(y, scores, n):
    # Each pair of transmitters has equal mass regardless of the scene counts.
    known = np.unique(y[y < n])
    unknown = np.unique(y[y >= n])
    if min(len(known), len(unknown)) < 2:
        raise ValueError('Deletion needs at least two transmitters on both sides')
    parts = [scores[y == t] for t in [*known, *unknown]]
    m = np.empty((len(known), len(unknown), scores.shape[1]))
    for i, pos in enumerate(parts[:len(known)]):
        for j, neg in enumerate(parts[len(known):]):
            m[i, j] = np.mean((pos[:, None] > neg)+.5*(pos[:, None] == neg), axis=(0, 1))
    return m


def main(config, primary_only=False):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, results = verify_predictions(root, cfg)
    data = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r for r in data['queries']}
    assert len(index) == len(ids) == 1728 and set(ids) == set(index)
    y, scene = [np.array([index[i][f] for i in ids]) for f in ('y', 'scene')]
    arms, primary = methods(cfg)
    metrics = read(root/'summary/metrics.json')
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('n', 'scene', 'known_records', 'unknown_records', 'known_devices', 'unknown_devices',
                  'arm', 'reference', 'auc', 'ref_auc', 'gain', 'known_min', 'known_max',
                  'unknown_min', 'unknown_max', 'positive_cells', 'total_cells'))
    for n in cfg['stages']:
        s = results['dura', n][1]
        np.testing.assert_array_equal(s, results['raw', n][1])
        for name in ['all', *np.unique(scene)]:
            sel = np.ones(len(y), bool) if name == 'all' else scene == name
            a = cells(y[sel], s[sel], n)
            k, u, _ = a.shape
            average = a.mean((0, 1))
            for j, arm in enumerate(arms):
                previous = next(r['auc'] for r in metrics if
                                (r['path'], r['n'], r['subset'], r['arm']) == ('dura', n, name, arm))
                np.testing.assert_allclose(average[j], previous, atol=1e-10)
            for j in ((arms.index(primary),) if primary_only else (5, 7)):
                for base in (1, 3, 5):
                    if base == j:
                        continue
                    delta = a[..., j]-a[..., base]
                    known = (delta.sum()-delta.sum(1))/((k-1)*u)
                    unknown = (delta.sum()-delta.sum(0))/(k*(u-1))
                    out.writerow([n, name, sum(y[sel] < n), sum(y[sel] >= n), k, u,
                                  arms[j], arms[base], average[j], average[base], delta.mean(),
                                  known.min(), known.max(), unknown.min(), unknown.max(),
                                  (delta > 0).sum(), delta.size])


if __name__ == '__main__':
    main(sys.argv[1], primary_only='--primary' in sys.argv[2:])

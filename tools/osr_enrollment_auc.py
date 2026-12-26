"""Score completed OSR predictions with fixed positive cohorts and fixed impostors."""
import csv
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.osr.score import methods, verify_predictions


def auc(a, b):
    return (rankdata(np.r_[a, b])[:len(a)].mean() - (len(a)+1)/2) / len(b)


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, paths = verify_predictions(root, cfg)
    arms, _ = methods(cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r['y'] for r in truth['queries']}
    assert len(index) == len(ids) == 1728 and set(index) == set(ids)
    y = np.array([index[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    stages = cfg['stages']
    fixed = y >= stages[-1]
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['n', 'arm', 'cohort', 'enrolled', 'records', 'accept', 'fixed_reject',
                'auc_vs_fixed', 'all_known_vs_fixed'])
    for n in stages:
        scores = paths['dura', n][1]
        assert np.array_equal(scores, paths['raw', n][1])
        for j, arm in enumerate(arms):
            z = scores[:, j]
            totals = 0.
            aggregate = auc(z[y < n], z[fixed])
            for lo, hi in zip([0]+stages[:-1], stages):
                m = (y >= lo) & (y < hi)
                area = auc(z[m], z[fixed])
                # Before enrollment both sets are unknown. This is only a ranking contrast.
                if hi <= n:
                    totals += (hi-lo)*area
                w.writerow([n, arm, hi, int(hi <= n), m.sum(), (z[m] >= 0).mean(),
                            (z[fixed] < 0).mean(), area, aggregate])
            assert abs(totals/n - aggregate) < 1e-10


if __name__ == '__main__':
    main(sys.argv[1])

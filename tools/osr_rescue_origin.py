"""Attribute extra accepts to their original enrollment and independent admission winner."""
import csv
import sys
from collections import Counter

import numpy as np
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.osr import removal as m
from experiments.osr.score import verify_predictions


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, result = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    names = truth['roster']
    mapping = {r['id']: r['y'] for r in truth['queries']}
    assert set(ids) == set(mapping) and len(ids) == 1728
    y = np.array([mapping[i] for i in ids])
    final = cfg['stages'][-1]
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['stage', 'arm', 'introduced', 'winner', 'role', 'tx', 'count'])
    for arm in m.ARMS[4:]:
        j = m.ARMS.index(arm)
        born = np.full(len(ids), -1)
        winner = np.full(len(ids), -1)
        prev = np.zeros(len(ids), bool)
        last = 0
        for n in cfg['stages']:
            p, s = result['dura', n]
            accepted = s[:, j] >= 0
            extra = accepted & (s[:, 3] < 0)
            with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
                assert np.array_equal(f['ids'], ids)
                h = f['evidence'][:, n:]
            fresh = extra & ~prev
            born[fresh] = n
            winner[fresh] = last + h[fresh, last:].argmax(1)
            assert np.all(born[extra] > 0)
            group = np.select([y >= final, y >= n, y == p], ['permanent', 'future', 'correct'], 'wrong')
            events = Counter((born[i], names[winner[i]], group[i], names[y[i]]) for i in np.flatnonzero(extra))
            for key, count in sorted(events.items()):
                w.writerow([n, arm, *key, count])
            prev, last = accepted, n


if __name__ == '__main__':
    main(sys.argv[1])

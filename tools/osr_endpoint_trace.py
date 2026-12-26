"""Score-only accounting of current template rechecks and historical extra admissions."""
import csv
import sys
import numpy as np

from experiments.osr import endpoint
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def main(config):
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, result = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    names = truth['roster']
    lookup = {r['id']: r['y'] for r in truth['queries']}
    assert set(ids) == set(lookup) and len(ids) == 1728
    y = np.array([lookup[i] for i in ids])
    final = cfg['stages'][-1]
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['n', 'arm', 'current', 'separated', 'role', 'prior', 'count', 'lost',
                'direct', 'inherited', 'changed', 'lost_changed'])
    previous = np.zeros(len(ids), bool)
    initial = np.full(len(ids), -1)
    start = 0
    for n in cfg['stages']:
        p, s = result['dura', n]
        g = endpoint.Membership.load(root/'osr'/f'state-{n}.npz').gate
        edges = g.params[f'edges_{n}']
        with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
            assert np.array_equal(ids, f['ids'])
            z = f['evidence'][:, n:]
        who = z.argmax(1)
        base, control = s[:, 3] >= 0, s[:, 4] >= 0
        fresh = control & ~previous & ~base
        initial[fresh] = start + z[fresh, start:].argmax(1)
        extra = control & ~base
        assert np.all(initial[extra] >= 0)
        changed = extra & (initial != who)
        assert np.all(~base | control)
        for i in range(3):
            lost = control & (s[:, 5+i] < 0)
            fail = z.max(1) < edges[who, i]
            assert not np.any(control & fail & ~lost)
            for k in range(n):
                for role, keep in [('correct', p == y), ('wrong', (p != y) & (y < n)),
                                   ('permanent', y >= final), ('future', (y >= n) & (y < final))]:
                    for flag in (True, False):
                        mask = control & (who == k) & keep & (base == flag)
                        if not mask.any():
                            continue
                        def count(a):
                            return int(np.sum(a & mask))
                        w.writerow([n, endpoint.ARMS[5+i], names[k], int(edges[k,0] > edges[k,1]),
                                    role, 'original' if flag else 'extra', mask.sum(), count(lost),
                                    count(fail), count(lost & ~fail), count(changed), count(changed & lost)])
        start, previous = n, control


if __name__ == '__main__':
    main(sys.argv[1])

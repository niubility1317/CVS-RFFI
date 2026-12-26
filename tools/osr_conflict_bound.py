"""Bound monotone fusion using an integer-verified dual of the conflict LP.

No predicted decisions are optimized. The relaxed cover problem suggests
two scalar weights, then an integer flow independently certifies the bound.
"""
import csv
import sys

import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix

from tools.osr_dominance import conflicts, flow_bound
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.osr.score import verify_predictions


def certify(edges, hit):
    k, u = edges.shape
    i, j = np.nonzero(edges)
    count = len(i)
    # Relax the binary error indicators. Variables are per vertex, not per edge.
    # Dual prices of the two budget constraints supply candidate integer capacities.
    rows = np.r_[np.arange(count), np.arange(count), np.full(k, count), np.full(hit.sum(), count+1)]
    cols = np.r_[i, k+j, np.arange(k), np.flatnonzero(hit)]
    values = np.r_[-np.ones(count*2), np.ones(k+hit.sum())]
    constraints = coo_matrix((values, (rows, cols)), shape=(count+2, k+u)).tocsr()
    obj = np.r_[np.zeros(k), np.ones(u)]
    rhs = np.r_[-np.ones(count), k//10, k//50]
    lp = linprog(obj, A_ub=constraints, b_ub=rhs, method='highs-ipm')
    if not lp.success:
        raise RuntimeError(lp.message)
    # Do not use floating point objective for the reported integer claim.
    c = 1000
    a, b = [int(round(v*c)) for v in -lp.ineqlin.marginals[-2:]]
    g = int(np.gcd(np.gcd(a, b), c))
    a, b, c = a//g, b//g, c//g
    if (a+b)*k+c*u+1 >= 2**31:
        raise OverflowError('Integer capacity overflow')
    value = flow_bound(edges, hit, a, b, c)
    lower = max(0, (value-a*(k//10)-b*(k//50)+c-1)//c)
    return a, b, c, value, lower, lp.fun


def run(config):
    cfg, _, root = runtime(config)
    ids, outcomes = verify_predictions(root, cfg)
    data = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r['y'] for r in data['queries']}
    assert set(ids) == set(index) and len(ids) == 1728
    y = np.array([index[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    paths = [root.parent/(root.name[:-2]+str(r)) for r in range(21, int(root.name[-2:])+1)]
    assert all(read(p/'summary/status.json')['complete'] for p in paths)
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['n', 'columns', 'path', 'edges', 'known_limit', 'loss_limit', 'unknown_limit',
                'a', 'b', 'c', 'flow', 'forced_unknown', 'lp_diagnostic', 'ceiling_R', 'excluded'])
    for n, sid in zip(cfg['stages'], cfg['splits'], strict=True):
        bank = []
        for p in paths:
            with np.load(p/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
                assert str(f['split']) == sid and np.array_equal(ids, f['ids'])
                assert f['names'].tolist() == data['roster'][:n]
                assert f['score'].shape == (1728, 8) and np.isfinite(f['score']).all()
                bank.append(f['score'])
        known = y < n
        k, u = int(known.sum()), int((~known).sum())
        for z in [np.column_stack(bank[:-1]), np.column_stack(bank)]:
            e = conflicts(z[known], z[~known])
            for path in ('raw', 'dura'):
                hit = outcomes[path, n][0][known] == y[known]
                a, b, c, f, low, lp = certify(e, hit)
                w.writerow([n, z.shape[1], path, e.sum(), k//10, k//50, u//10, a, b, c, f,
                            low, lp, 1-low/u, int(low > u//10)])


if __name__ == '__main__':
    run(sys.argv[1])

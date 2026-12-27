"""Necessary simultaneous scene budgets for monotone combinations of frozen OSR scores."""
import csv
import sys
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix, csr_matrix, hstack, vstack
from scipy.sparse.csgraph import maximum_flow
from tools.osr_dominance import conflicts


def denominators(y, mask):
    labels, ids, counts = np.unique(y[mask], return_inverse=True, return_counts=True)
    if not len(labels):
        raise ValueError('Missing scene population')
    out = np.zeros(len(y), dtype=np.int64)
    out[mask] = len(labels)*counts[ids]
    return out


def budgets(y, n, scene, hits):
    known = y < n
    groups = [('all', np.ones(len(y), dtype=bool))]
    groups.extend((str(s), scene == s) for s in np.unique(scene))
    for name, sel in groups:
        dk, du = denominators(y, sel & known), denominators(y, sel & ~known)
        yield name+'/known', 10, dk
        yield name+'/unknown', 10, du
        for key, correct in hits.items():
            # Loss divides by all known samples of each TX, including wrong nominations.
            yield name+'/loss_'+key, 50, dk*correct


def integer_terms(terms, max_budget=52):
    """Valid only for binary errors at the original budgets, not for scaled risks.

    For sum(a/d*x)<=1, multiply by b+1 and round each positive cost strictly
    down to an integer. The integer sum is < b+1, so it is at most b.
    """
    names, num, den = [], [], []
    for name, a, d in terms:
        names.append(name)
        num.append(np.where(d>0, a, 0))
        den.append(d)
        for b in range(1,max_budget+1):
            value = np.floor_divide((b+1)*a-1,d,where=d>0,out=np.zeros_like(d))
            if np.any(value*d > b*a):
                names.append(f'{name}@{b}')
                num.append(value)
                den.append(np.full_like(d,b))
    return names, np.stack(num), np.stack(den)


def certificate(mask, terms, *, integer=False):
    k, u = mask.shape
    i, j = np.nonzero(mask)
    if not len(i):
        return 0, 1, []
    if integer:
        names, num, den = integer_terms(terms)
    else:
        names = [t[0] for t in terms]
        num = np.array([a for _, a, _ in terms], dtype=np.int64)[:, None]
        den = np.stack([d for _, _, d in terms])
    rates = np.divide(num, den, where=den > 0, out=np.zeros_like(den, dtype=float))
    # Minimize the maximum fraction of any budget consumed by a fractional vertex cover.
    edge = coo_matrix((-np.ones(2*len(i)), (np.tile(np.arange(len(i)), 2),
                       np.r_[i, k+j])), shape=(len(i), k+u+1))
    cap = hstack((csr_matrix(rates), -np.ones((len(names), 1))))
    lp = linprog(np.r_[np.zeros(k+u), 1.], A_ub=vstack((edge, cap), format='csr'),
                 b_ub=np.r_[-np.ones(len(i)), np.zeros(len(names))], method='highs-ipm')
    if not lp.success:
        raise RuntimeError(lp.message)
    prices = np.maximum(0, np.rint(-lp.ineqlin.marginals[-len(names):]*10**7)).astype(np.int64)
    total = int(prices.sum())
    # Only exact integer inequalities decide the certificate. Round costs down per term.
    cost = np.floor_divide(prices[:, None]*num, den, where=den > 0,
                           out=np.zeros_like(den)).sum(0)
    limit = int(cost.sum())+1
    if not total or limit >= 2**31:
        raise ValueError('Unsupported integer capacities')
    source, sink = k+u, k+u+1
    rows = np.r_[np.full(k, source), i, k+np.arange(u)]
    cols = np.r_[np.arange(k), k+j, np.full(u, sink)]
    values = np.r_[cost[:k], np.full(len(i), limit), cost[k:]]
    graph = csr_matrix((values, (rows, cols)), shape=(sink+1, sink+1))
    transfer = maximum_flow(graph, source, sink).flow[:k, k:k+u]
    assert (transfer.data >= 0).all() and mask[transfer.nonzero()].all()
    assert (np.asarray(transfer.sum(axis=1)).ravel() <= cost[:k]).all()
    assert (np.asarray(transfer.sum(axis=0)).ravel() <= cost[k:]).all()
    return int(transfer.sum()), total, [(key, int(p)) for key, p in zip(names, prices) if p]


def main(config, *, integer=False, stages=None):
    from experiments.pamf_phase2_practical.io import read
    from experiments.pamf_phase2_practical.scalr_pilot import runtime
    from experiments.osr.score import verify_predictions
    cfg, _, root = runtime(config)
    ids, outcomes = verify_predictions(root, cfg)
    data = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r for r in data['queries']}
    assert set(ids) == set(index) and len(ids) == 1728
    y = np.array([index[i]['y'] for i in ids])
    scene = np.array([index[i]['scene'] for i in ids])
    assert len(np.unique(scene)) == 6 and np.array_equal(np.bincount(y), np.full(36, 48))
    paths = [root.parent/(root.name[:-2]+str(r)) for r in range(21, int(root.name[-2:])+1)]
    assert all(read(p/'summary/status.json')['complete'] for p in paths)
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(('n', 'columns', 'path', 'edges', 'flow', 'budget', 'lower_ratio', 'excluded', 'prices'))
    for n, sid in zip(cfg['stages'], cfg['splits'], strict=True):
        if stages is not None and n not in stages:
            continue
        bank = []
        for p in paths:
            with np.load(p/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
                assert str(f['split']) == sid and np.array_equal(ids, f['ids'])
                assert f['names'].tolist() == data['roster'][:n]
                z = f['score']
                assert z.shape == (1728, 8) and np.isfinite(z).all()
                bank.append(z)
        known = y < n
        order = np.r_[np.flatnonzero(known), np.flatnonzero(~known)]
        z = np.column_stack(bank)
        edges = conflicts(z[known], z[~known])
        for mode in ('raw', 'dura', 'shared'):
            hits = {key: outcomes[key, n][0][order] == y[order] for key in ('raw', 'dura')
                    if key == mode or mode == 'shared'}
            terms = list(budgets(y[order], n, scene[order], hits))
            f, b, prices = certificate(edges, terms, integer=integer)
            out.writerow((n, z.shape[1], mode, int(edges.sum()), f, b, f/b, int(f > b),
                          '|'.join(key+'='+str(v) for key, v in prices)))


if __name__ == '__main__':
    main(sys.argv[1], integer='--integer' in sys.argv[2:])

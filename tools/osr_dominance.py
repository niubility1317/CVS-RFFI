"""Score-side lower bounds on unavoidable errors of coordinatewise monotone fusion.

Run on N607 in the completed r34 release with PYTHONPATH=.:code. Only aggregate
counts leave the scoring process. No instance list, fitted rule or threshold.
"""
import csv
import sys

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import maximum_bipartite_matching, maximum_flow
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime
from experiments.osr.score import verify_predictions


def conflicts(a, b):
    """Edge i,j iff accepting known i also forces accepting unknown j."""
    mask = np.ones((len(a), len(b)), dtype=bool)
    for k in range(a.shape[1]):
        mask &= a[:, k, None] <= b[None, :, k]
    return mask


def matching(mask):
    assignment = maximum_bipartite_matching(csr_matrix(mask), perm_type='column')
    left = np.flatnonzero(assignment >= 0)
    assert len(set(assignment[left])) == len(left) and mask[left, assignment[left]].all()
    return len(left)


def flow_bound(edges, hit, a, b, c):
    """Each violated edge needs at least one paid endpoint. Return an integer dual certificate."""
    k, u = edges.shape
    i, j = np.nonzero(edges)
    wl = a + b*hit.astype(np.int64)
    wr = np.full(u, c)
    source, sink = k+u, k+u+1
    rows = np.r_[np.full(k, source), i, k+np.arange(u)]
    cols = np.r_[np.arange(k), k+j, np.full(u, sink)]
    val = np.r_[wl, np.full(len(i), int(wl.sum()+wr.sum()+1)), wr]
    graph = csr_matrix((val, (rows, cols)), shape=(sink+1, sink+1))
    f = maximum_flow(graph, source, sink)
    # Check feasibility explicitly. The flow across known/unknown edges is a lower bound
    # regardless of whether the solver achieved maximality.
    paid = f.flow[:k, k:k+u]
    assert (paid.data >= 0).all() and int(paid.sum()) == f.flow_value
    assert (np.asarray(paid.sum(1)).ravel() <= wl).all()
    assert (np.asarray(paid.sum(0)).ravel() <= wr).all()
    assert edges[paid.nonzero()].all()
    return int(f.flow_value)


def certificates(edges, hit):
    k, u = edges.shape
    m, h = matching(edges), matching(edges[hit])
    best = (0, 0, 0, 1, 0)
    for a, b, c in [(1,0,1),(0,1,1),(1,1,1),(1,2,1),(1,3,2),(1,1,2),
                    (1,0,2),(0,1,2),(1,2,4),(1,0,4),(0,1,4),(1,1,4)]:
        value = flow_bound(edges, hit, a, b, c)
        if (a,b,c) in [(1,0,1),(0,1,1)]:
            assert value == (m if a else h)
        lower = (value-a*(k//10)-b*(k//50)+c-1)//c
        if lower > best[0]:
            best = lower, a, b, c, value
    return m, h, *best


def main():
    cfg, _, root = runtime('configs/osr_precision.json')
    roots = [root.parent/(cfg['run_id'][:-2]+str(j)) for j in range(21, 35)]
    status = [read(folder/'summary/status.json') for folder in roots]
    assert all(s['complete'] and s['queries'] == 1728 for s in status)
    ids, results = verify_predictions(root, cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {r['id']: r['y'] for r in truth['queries']}
    assert set(index) == set(ids) and len(index) == 1728
    y = np.array([index[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    w = csv.writer(sys.stdout, lineterminator='\n')
    w.writerow(['n','family','path','columns','known','unknown','correct','edges','disjoint',
                'disjoint_correct','known_limit','loss_limit','unknown_limit','forced_unknown',
                'ceiling_R','weight_known','weight_correct','weight_unknown','flow','excluded'])
    for n, sid in zip(cfg['stages'], cfg['splits'], strict=True):
        bank, primary = [], []
        for folder, info in zip(roots, status, strict=True):
            with np.load(folder/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
                assert np.array_equal(f['ids'], ids) and str(f['split']) == sid
                assert f['names'].tolist() == truth['roster'][:n]
                scores = f['score']
                assert scores.shape == (1728, 8) and np.isfinite(scores).all()
                bank.append(scores)
                primary.append(scores[:, f['arms'].tolist().index(info['primary'])])
        all_scores, core = np.column_stack(bank), np.column_stack(primary)
        known = y < n
        k, u = int(known.sum()), int((~known).sum())
        for label, z in [('primary_sign', core >= 0), ('all_sign', all_scores >= 0),
                         ('primary_score', core), ('all_score', all_scores)]:
            e = conflicts(z[known], z[~known])
            for path in ('raw', 'dura'):
                hit = results[path,n][0][known] == y[known]
                m, h, lower, a, b, c, value = certificates(e, hit)
                w.writerow([n, label, path, z.shape[1], k, u, hit.sum(), e.sum(), m, h,
                            k//10, k//50, u//10, lower, 1-lower/u, a, b, c, value, int(lower > u//10)])


def delta(config):
    """Post-score diagnostics against r21-r34. Do not train or select a fusion rule."""
    from experiments.osr.score import methods
    cfg, _, root = runtime(config)
    assert read(root/'summary/status.json')['complete']
    ids, results = verify_predictions(root, cfg)
    arms, _ = methods(cfg)
    truth = read(root.parent/cfg['reference_run']/'private/truth.json')
    index = {row['id']: row['y'] for row in truth['queries']}
    assert set(ids) == set(index) and len(ids) == 1728
    y = np.array([index[i] for i in ids])
    assert np.array_equal(np.bincount(y), np.full(36, 48))
    out = csv.writer(sys.stdout, lineterminator='\n')
    out.writerow(['n', 'path', 'extra', 'width', 'before', 'reversed', 'joint', 'after',
                  'matching', 'forced_unknown', 'unknown_limit', 'ceiling_R', 'a', 'b', 'c', 'flow'])
    for n, split in zip(cfg['stages'], cfg['splits'], strict=True):
        bank = []
        for number in range(21, 35):
            d = root.parent/(cfg['run_id'][:-2]+str(number))
            assert read(d/'summary/status.json')['complete']
            with np.load(d/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
                assert np.array_equal(f['ids'], ids) and str(f['split']) == split
                assert f['names'].tolist() == truth['roster'][:n]
                bank.append(f['score'])
        old = np.column_stack(bank)
        assert old.shape == (len(y),112) and np.isfinite(old).all()
        known = y < n
        graph = conflicts(old[known], old[~known])
        new = results['dura', n][1]
        with np.load(root/'osr'/f'pred-{n}.npz', allow_pickle=False) as f:
            assert np.array_equal(f['ids'], ids)
            groups = f['evidence'].reshape(len(ids), 4, n)
        assert np.isfinite(groups).all()
        cases = [(arm, new[:, j:j+1]) for j, arm in enumerate(arms)]
        cases += [('all_new', new)]
        cases += [('vector_'+arm, groups[:, j]) for j, arm in enumerate(arms[:4:2]+arms[5::2] if cfg['verifier']=='compact_bank' else arms[::2])]
        for label, z in cases:
            left = graph & conflicts(z[known], z[~known])
            joint = ''
            if z.shape[1] == 1:
                joint = int((graph & (z[known] >= 0) & (z[~known].T < 0)).sum())
                assert joint <= graph.sum()-left.sum()
            for path in ('raw', 'dura'):
                hit = results[path, n][0][known] == y[known]
                m, _, low, a, b, c, f = certificates(left, hit)
                u = (~known).sum()
                out.writerow([n, path, label, z.shape[1], graph.sum(), graph.sum()-left.sum(), joint,
                              left.sum(), m, low, u//10, 1-low/u, a, b, c, f])


if __name__ == '__main__':
    if len(sys.argv) == 1:
        main()
    else:
        delta(sys.argv[1])

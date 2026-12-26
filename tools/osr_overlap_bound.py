"""Descriptive LP relaxation for a gate observing two binary decisions only."""
import csv
import json
import sys
from itertools import product
from pathlib import Path

import numpy as np
from scipy.optimize import linprog


def bounds(rows):
    events = ['both','neither','raw_only','restored_only']
    data = {role:{r['event']:r for r in rows if r['role']==role}
            for role in ('known','restored_hit','unknown')}
    def hist(role):
        if set(data[role])!=set(events):
            raise ValueError('Missing joint decision group')
        counts = np.array([data[role][e]['count'] for e in events],float)
        if any(v['total']!=counts.sum() for v in data[role].values()):
            raise ValueError('Non-exhaustive decision groups')
        return counts
    k,a,u = map(hist,('known','restored_hit','unknown'))
    if not k.sum() or not u.sum() or (a>k).any():
        raise ValueError('Invalid known, hit or unknown counts')
    n = k.sum()
    k,a,u = k/n,a/n,u/u.sum()
    # Variables are group-level acceptance probabilities. Never save their values.
    lower = np.array([.90,a.sum()-.02])
    m = np.stack((k,a))
    opt = linprog(u,A_ub=-m,b_ub=-lower,bounds=(0.,1.),method='highs')
    if not opt.success:
        raise RuntimeError(opt.message)
    rules = np.array(list(product([0.,1.],repeat=4)))
    feasible = rules[(rules@m.T>=lower-1e-12).all(1)]
    det = 1.-float(np.min(feasible@u))
    tv = abs(k-u).sum()/2
    relaxed = 1.-float(opt.fun)
    if not det<=relaxed+1e-9 or relaxed>.10+tv+1e-9:
        raise ValueError('Inconsistent deterministic, randomized and TV bounds')
    return dict(B=float(a.sum()),deterministic_rules=len(feasible),deterministic_R=max(0.,det),
                randomized_R=max(0.,relaxed),TV=float(tv),TV_required=.8)


def write_bound(folder):
    rows = json.loads((folder/'overlap.json').read_text('utf8'))
    devices = json.loads((folder/'devices.json').read_text('utf8'))
    for n in (6,11,16,26):
        mask = [r for r in devices if r['path']=='dura' and r['n']==n and r['arm']=='change_update']
        if len(mask)!=36 or any(r['count']!=48 for r in mask):
            raise ValueError('This calculation needs the balanced 48-query panel')
    return [dict(n=n,**bounds([r for r in rows if r['n']==n])) for n in (6,11,16,26)]


if __name__=='__main__':
    result = write_bound(Path(sys.argv[1]))
    with Path(sys.argv[2]).open('x',encoding='utf-8-sig',newline='') as f:
        writer = csv.DictWriter(f,fieldnames=result[0],lineterminator='\n')
        writer.writeheader()
        writer.writerows(result)

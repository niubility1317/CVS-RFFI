"""Post-score paired accounting, no optimization and no cross-window predictions.

Run from N607 project root. Emits only cohort counts, never query-level rows.
"""
from pathlib import Path
import json
import numpy as np

LEGACY = "20261226-phase2-osr-continual-wisig-s2026092701-r120"
BASE = "20261229-phase2-osr-aligned-wisig-s2026092701-r126"
CROP = "20261229-phase2-osr-aligned-wisig-s2026092701-r127"


def decompose(y, n, left, right):
    p, a = left
    q, b = right
    known = y < n
    both = (p == y) & (q == y)
    corrected = (p != y) & (q == y)
    spoiled = (p == y) & (q != y)
    u = ~known
    count = lambda mask: int(mask.sum())
    row = dict(correct_both=count(both), nomination_gains=count(corrected),
               nomination_losses=count(spoiled), gained_and_pass=count(corrected & b),
               lost_previously_passed=count(spoiled & a),
               same_correct_opened=count(both & ~a & b), same_correct_blocked=count(both & a & ~b),
               correct_accept_left=count((p==y) & a), correct_accept_right=count((q==y) & b),
               unknown_held_name=count(u & (p==q)), unknown_changed_name=count(u & (p!=q)),
               unknown_false_left=count(u & a), unknown_false_right=count(u & b))
    for mask, label in ((p==q, "same"), (p!=q, "changed")):
        row[label+"_unknown_opened"] = count(u & mask & ~a & b)
        row[label+"_unknown_closed"] = count(u & mask & a & ~b)
    delta = row['correct_accept_right'] - row['correct_accept_left']
    assert delta == (row['gained_and_pass'] - row['lost_previously_passed'] +
                     row['same_correct_opened'] - row['same_correct_blocked'])
    assert row['unknown_false_right']-row['unknown_false_left']==sum(
        row[s+'_unknown_opened']-row[s+'_unknown_closed'] for s in ('same','changed'))
    return row


def main():
    root=Path('runs')
    get=lambda f:json.loads(f.read_text(encoding='utf8'))
    states = {r:get(root/r/'summary/status.json') for r in (LEGACY, BASE, CROP)}
    assert all(d['complete'] and d['predictions']==4 and d['queries']==1728 for d in states.values())
    assert states[CROP]['classifier_ref']==BASE and states[CROP]['builder']['split_ids']==states[BASE]['split_ids']
    rows=[]
    for run in (LEGACY,BASE,CROP):
        head=states[run].get("classifier_ref",run)
        for n in (6,11,16,26):
            with np.load(root/head/'practical'/f'pred-{n}.npz',allow_pickle=False) as a, \
                 np.load(root/run/'osr'/f'pred-{n}.npz',allow_pickle=False) as b:
                assert np.array_equal(a['ids'],b['ids']) and np.array_equal(a['names'],b['names'])
                assert str(a['split'])==str(b['split']) and len(set(a['ids']))==1728
                assert np.isfinite(b['score']).all() and len(b['names'])==n
                rows.append((run,n,a['ids'],a['names'],a['y'],b['score'],b['arms'].tolist()))
    truth=get(root/"20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json")
    labels={r['id']:r['y'] for r in truth['queries']}
    ids=rows[0][2]
    y=np.array([labels[i] for i in ids])
    assert len(labels)==len(ids) and np.array_equal(np.bincount(y),np.full(36,48))
    data={}
    for run,n,keys,names,p,s,arms in rows:
        assert names.tolist()==truth['roster'][:n] and np.array_equal(keys,ids)
        assert np.all((p>=0)&(p<n))
        for j,arm in enumerate(arms):
            data[run,n,arm]=(p,s[:,j]>=0)
    for n in (6,11,16,26):
        for arm in ('exact_offset','linear_link','neighbor_ratio','plane_margin','within_local'):
            pair = (BASE,arm,CROP,'plane_margin') if arm=='within_local' else (LEGACY,arm,CROP,arm)
            x,u,z,v=pair
            for name,m in [('all',np.ones(len(y),bool)),('permanent',y>=26),
                           ('old',y<6),('incremental',(y>=6)&(y<n))]:
                if not m.any():continue
                a,b=([w[m] for w in data[r,n,k]] for r,k in ((x,u),(z,v)))
                yield dict(n=n,subset=name,left=x[-4:]+'/'+u,right=z[-4:]+'/'+v,**decompose(y[m],n,a,b))


if __name__=='__main__':
    print(json.dumps(list(main()),allow_nan=False))

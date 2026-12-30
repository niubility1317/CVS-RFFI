"""Independent decomposition of AUROC increments into two role effects and a fixed-cohort effect."""
from pathlib import Path
import json
import sys
import numpy as np


def area(y,s,known,unknown):
    if not (known.any() and unknown.any()):
        return None
    _,ix,counts=np.unique(y[known],return_inverse=True,return_counts=True)
    w=1./(len(counts)*counts[ix])
    _,idx,num=np.unique(y[unknown],return_inverse=True,return_counts=True)
    v=1./(len(num)*num[idx])
    order=np.argsort(s[unknown])
    x=s[unknown][order]
    cum=np.r_[0.,np.cumsum(v[order])]
    return float(w@(cum[np.searchsorted(x,s[known],'left')]+cum[np.searchsorted(x,s[known],'right')])*.5)


def change(y,u,v,b,n):
    old=y<b
    add=(y>=b)&(y<n)
    rest=y>=n
    if not (old.any() and add.any() and rest.any()):
        return None
    o,amount,r=[len(np.unique(y[z])) for z in (old,add,rest)]
    before=area(y,u,old,~old)
    after=area(y,v,~rest,rest)
    initial=area(y,u,old,rest)
    current=area(y,v,old,rest)
    future=area(y,u,old,add)
    admitted=area(y,v,add,rest)
    leave=amount/(amount+r)*(initial-future)
    movement=current-initial
    enter=amount/(o+amount)*(admitted-current)
    assert abs(after-before-leave-movement-enter)<1.e-10
    hit_before=u>=0
    hit_after=v>=0
    return dict(old=b,n=n,before=before,after=after,delta=after-before,remaining_before=initial,
                remaining_after=current,arrival_as_negative=future,arrival_as_positive=admitted,
                leave=leave,movement=movement,enter=enter,
                opened=int((rest&~hit_before&hit_after).sum()),closed=int((rest&hit_before&~hit_after).sum()),
                old_count=int(old.sum()),new_count=int(add.sum()),rest_count=int(rest.sum()))


def analyze(root):
    def read(f):
        return json.loads(f.read_text(encoding='utf8'))
    status=read(root/'summary/status.json')
    assert status['complete'] and status['predictions']==5
    ref=root.parent/'20261226-phase2-osr-continual-wisig-s2026092701-r02'
    truth=read(ref/'private/truth.json')['queries']
    y=np.array([v['y'] for v in truth])
    days=np.array([v['day'] for v in truth])
    scene=np.array([v['scene'] for v in truth])
    rows=[]
    subsets={'all':np.ones(len(y),bool)}
    for k in (days,scene):
        subsets.update({str(s):k==s for s in np.unique(k)})
    prior=None
    for n in (6,8,11,16,26):
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            order={key:i for i,key in enumerate(f['ids'])}
            assert len(order)==len(y) and f['arms'].tolist()==status['arms']
            ix=[order[v['id']] for v in truth]
            now=f['scores'][ix,status['arms'].index(status['primary'])]
        if prior is not None:
            for label,m in subsets.items():
                changes=change(y[m],prior[m],now[m],b,n)
                if changes is not None:
                    rows.append(dict(run=root.name,arm=status['primary'],subset=label,**changes))
        prior,b=now,n
    return rows


if __name__=='__main__':
    print(json.dumps([r for run in sys.argv[1:] for r in analyze(Path('runs')/run)]))

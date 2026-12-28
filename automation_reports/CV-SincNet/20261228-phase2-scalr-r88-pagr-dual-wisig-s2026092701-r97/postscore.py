"""Offline comparisons after the independent scoring process, run at the N607 project root."""
from pathlib import Path
import json
import numpy as np
from scipy.stats import rankdata
root=Path('runs/20261228-phase2-scalr-r88-pagr-dual-wisig-s2026092701-r97')
assert json.load(open(root/'predictions_complete.json'))['status']=='ALL_PREDICTIONS_FIXED'
assert json.load(open(root/'results/verdict.json'))['status']=='SCORED'
r96=Path('runs/20261228-phase2-scalr-r88-pagr-legacy-mix03-s2026092701-r96')
old_osr=Path('runs/20261227-phase2-osr-clean-r88-wisig-s2026092701-r01/practical')
reference=[]
effects=[]
bounds=[]
difference=[]
caps=Path('runs/20261029-phase2-threepool-episodes-s2026102901-r01')
truth=json.load(open('runs/20261226-phase2-osr-continual-wisig-s2026092701-r02/private/truth.json'))
lookup={z['id']:z['y'] for z in truth['queries']}
for mode in ('legacy','aligned'):
 for rx in ['1-1','14-7','1-20']:
  opened=rx=='1-20'
  out=root/('open' if opened else 'closed')/mode/rx
  for n in [0,5,10,20]:
   with np.load(out/f'pred-{n}.npz',allow_pickle=False) as a:
    size=n+6
    ids=a['ids']
    if mode=='legacy':
     if opened:
      with np.load(old_osr/f'pred-{size}.npz',allow_pickle=False) as prev:
       assert np.array_equal(prev['ids'],ids)
       reference.append(dict(rx=rx,classes=size,path='raw',count=len(ids),changed=int((a['raw']!=prev['y']).sum())))
     else:
      for key,arm in [('S0Q0','raw'),('PGT2_F','pagr')]:
       with np.load(r96/key/'P01/MIX03'/rx/f'pred-{n}.npz',allow_pickle=False) as prev:
        assert np.array_equal(prev['query_indices'],ids)
        reference.append(dict(rx=rx,classes=size,path=arm,count=len(ids),changed=int((prev['predicted_indices']!=a[arm]).sum())))
    else:
     with np.load(root/('open' if opened else 'closed')/'legacy'/rx/f'pred-{n}.npz',allow_pickle=False) as prev:
      assert np.array_equal(ids,prev['ids']) and np.array_equal(a['names'],prev['names'])
    raw,rec,dual=(a[k] for k in ['raw','pagr','dual'])
    if opened:
     y=np.array([lookup[i] for i in ids])
     known=y<size
     # Each enrolled or unknown device has 48 records. This is a score-side curve, never a deployed cutoff.
     assert np.all(np.bincount(y)==48)
     for g in ('raw','pagr','add','consistent'):
      s=a['gate_'+g]
      idx=np.argsort(-s,kind='stable');ends=np.r_[np.diff(s[idx])!=0,True]
      k=np.r_[0,np.cumsum(known[idx])[ends]]/known.sum()
      h=np.r_[0,np.cumsum((dual==y)[idx])[ends]]/known.sum()
      u=np.r_[0,np.cumsum(~known[idx])[ends]]/(~known).sum()
      auc=(rankdata(s)[known].mean()-(known.sum()+1)/2)/(~known).sum()
      bounds.append(dict(mode=mode,classes=size,gate=g,auc=100*auc,correct_at_10FAR=100*max(h[u<=.1]),
          accept_at_10FAR=100*max(k[u<=.1]),best_reject_under_protection=100*(1-min(u[(k>=.9)&(h>=h[-1]-.02)]))))
     continue
    with np.load(caps/'score_only/P01/MIX03'/(rx+'.npz'),allow_pickle=False) as t:y=t['labels'][ids]
    for group,mask in [('old',y<6),('new',y>=6)]:
     if not mask.any():continue
     x,z,b=raw==y,rec==y,dual==y
     def num(test):return int((mask&test).sum())
     effects.append(dict(mode=mode,rx=rx,classes=size,group=group,count=num(mask),
        agree=num(raw==rec),agreed_correct=num((raw==rec)&x),only_raw=num(x&~z),only_pagr=num(z&~x),
        both_wrong=num(~x&~z),saved_raw=num(x&~z&b),saved_pagr=num(z&~x&b),lost_both=num(x&z&~b),fixed_both=num(~x&~z&b)))
     for arm in ('raw','pagr','mean','rank','dual'):
      a0=a[arm]
      shift=(a0<6)!=(y<6)
      difference.append(dict(mode=mode,classes=size,rx=rx,group=group,arm=arm,
                             count=num(mask),wrong_group=num(shift),wrong_rank=num(~shift&(a0!=y)),correct=num(a0==y)))
print(json.dumps(dict(replay=reference,bounds=bounds,complement=effects,group_errors=difference)))

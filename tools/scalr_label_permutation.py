"""Relabel all cohorts jointly on P01 K5 registered supports. No query files or scoring input."""
import argparse
import csv
import json
from dataclasses import replace
from pathlib import Path

import numpy as np

from experiments.pamf_phase2_practical.scalr_confirm import Registration, band_scores


def load_support(root,rx):
    path = Path('S0Q0')/rx
    with np.load(root/'20261226-phase2-scalr-local-mix03-s2026092701-r20'/path/'local-20.npz',
                 allow_pickle=False) as src:
        data = {k[2:]:src[k] for k in src.files if k.startswith('f_')}
        ids,fixed,stage = src['ids'],json.loads(src['fixed'].item()),src['version'].item()
        assert len(set(ids))==130 and np.array_equal(src['y'],np.arange(130)//5)
    with np.load(root/'20261226-phase2-scalr-wave-mix03-s2026092701-r28'/path/'wave-20.npz',
                 allow_pickle=False) as waves:
        assert waves['stage'].item()==stage
        iq = waves['support']
        data['observed_iq'] = np.stack((iq.real,iq.imag),axis=1)
    return data,ids,fixed


def audit(root,rx,*,rephase=False,exchange=False,concord=False,prism=False,renew=False,accord=False,reconcile=False,contrast=False,align=False,neighbor=False):
    method=next((m for m,enabled in [('neighbor',neighbor),('align',align),('contrast',contrast),('reconcile',reconcile),('accord',accord),('renew',renew),('prism',prism),
                                     ('concord',concord),('exchange',exchange),('rephase',rephase)] if enabled),'periodic')
    data,ids,fixed=load_support(root,rx)
    rng = np.random.default_rng(607)
    bounds = (0,6,11,16,26)
    order = np.concatenate([rng.permutation(np.arange(a,b)) for a,b in zip(bounds,bounds[1:])])
    original,permuted = None,None
    def subset(index,columns):
        partial = {key:value[index] for key,value in data.items()}
        partial['teacher_probs'] = partial['teacher_probs'][:,columns]
        return partial
    for a,b in zip(bounds,bounds[1:]):
        def add(s,cols):
            take = (cols[a:b,None]*5+np.arange(5)).ravel()
            payload = subset(take,cols[:6])
            y = np.arange(5*a,5*b)//5
            names = tuple('label'+str(i) for i in range(a,b))
            if not a:
                return Registration.start(names,payload,y,ids[take],path='S0Q0',version=str(b),
                                         fixed=fixed,readout=method)
            return s.append(names,payload,y,ids[take],version=str(b))
        original = add(original,np.arange(26))
        permuted = add(permuted,order)
        for key in ((method,) if method!='periodic' else ('periodic','revision','quorum')):
            def predict(s,cols):
                return band_scores(replace(s,readout=key),subset(slice(0,5*b),cols[:6]))[key]
            ref = predict(original,np.arange(26))
            alt = predict(permuted,order)[:,np.argsort(order[:b])]
            diff = np.abs(alt-ref)
            yield dict(receiver=rx,method=key,classes=b,support_rows=len(ref),
                       winners_changed=int((ref.argmax(1)!=alt.argmax(1)).sum()),
                       mean_abs=float(diff.mean()),max_abs=float(diff.max()))


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    group=ap.add_mutually_exclusive_group()
    group.add_argument('--rephase',action='store_true')
    group.add_argument('--neighbor',action='store_true')
    group.add_argument('--align',action='store_true')
    group.add_argument('--contrast',action='store_true')
    group.add_argument('--reconcile',action='store_true')
    group.add_argument('--accord',action='store_true')
    group.add_argument('--renew',action='store_true')
    group.add_argument('--prism',action='store_true')
    group.add_argument('--concord',action='store_true')
    group.add_argument('--exchange',action='store_true')
    args=ap.parse_args()
    rows=[r for rx in ('1-1','14-7') for r in audit(args.root,rx,rephase=args.rephase,exchange=args.exchange,concord=args.concord,prism=args.prism,renew=args.renew,accord=args.accord,reconcile=args.reconcile,contrast=args.contrast,align=args.align,neighbor=args.neighbor)]
    with args.output.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(rows)

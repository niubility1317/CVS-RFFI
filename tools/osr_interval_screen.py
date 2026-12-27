"""Separate new rejections from those carried through a base acceptance interval."""
import csv
import sys

import numpy as np
from scipy.stats import rankdata

from experiments.osr.score import verify_predictions
from experiments.osr.witness_persistence import ARMS,branch
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(x,a,b):
    k,m=int(a.sum()),int(b.sum())
    if not k or not m:
        return ''
    r=rankdata(np.r_[x[a],x[b]])
    return (r[:k].sum()-k*(k+1)/2)/(k*m)


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='witness_persistence' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','arm','group','group_count','base_live','base_continuous',
                  'accepted','blocked','blocked_in_continuous','current_block','inherited_only',
                  'first6','first11','first16','first26','support_n','budget','held_lost',
                  'cut','score_auc','continuous_auc','affected_tx','largest_tx'])
    for path in cfg['paths']:
        first=np.zeros((2,len(y)),int)
        continuous=np.ones(len(y),bool)
        start=0
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                h=f['evidence'].reshape(len(y),4,n)[:,1]
                margin=branch.margins(h,f['witness'])[:,[2,1]]
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                cut,held,budget=f[f'screen_{n}']
            base=s[:,3]>=0
            continuous&=base
            groups={'hit':y==pred,'miss':(y<n)&(y!=pred),'old_hit':(y<6)&(y==pred),
                    'history_hit':(y>=6)&(y<start)&(y==pred),'batch_hit':(y>=start)&(y==pred)&(start>0),
                    'future':(y>=n)&(y<26),'permanent':y>=26}
            for k in range(2):
                bad=base&(margin[:,k]<cut[k])
                first[k,~base]=0
                first[k,bad&(first[k]==0)]=n
                for chain in (0,1):
                    col=4+2*k+chain
                    active=s[:,col]>=0
                    failed=first[k] if chain else np.where(bad,n,0)
                    np.testing.assert_array_equal(active,base&(failed==0))
                    removed=base&~active
                    for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                        a,b=idx&groups['hit'],idx&groups['permanent']
                        score=auc(margin[:,k],a&base,b&base)
                        stable=auc(margin[:,k],a&continuous,b&continuous)
                        for group,subset in groups.items():
                            mask=idx&subset
                            counts=np.bincount(y[mask&removed],minlength=36)
                            flags=[base,continuous,active,removed,continuous&removed,bad,removed&~bad]
                            flags.extend(failed==c for c in cfg['stages'])
                            out.writerow((path,n,label,ARMS[col],group,mask.sum(),
                                          *[int((mask&v).sum()) for v in flags],5*n,int(budget[k]),
                                          int(held[k]),cut[k],score,stable,(counts>0).sum(),counts.max()))
            start=n


if __name__=='__main__':
    main(sys.argv[1])

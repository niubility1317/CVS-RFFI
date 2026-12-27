"""Evaluate the frozen time/PA witnesses at the same R58 recovery events."""
import csv
import sys

import numpy as np

from experiments.osr import admission
from experiments.osr.branch_correlation import ARMS, margins
from experiments.osr.reciprocal_review import corroboration
from experiments.osr.score import verify_predictions
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(x,a,b):
    if not (a.any() and b.any()):
        return ''
    d=x[a,None]-x[b]
    return np.mean((d>0)+.5*(d==0))


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='branch_correlation' and read(root/'summary/status.json')['complete']
    ids,outputs=verify_predictions(root,cfg)
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    by_id={v['id']:v for v in truth['queries']}
    assert len(ids)==len(by_id)==1728 and set(ids)==set(by_id)
    y,day=(np.array([by_id[i][key] for i in ids]) for key in ('y','day'))
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['path','n','subset','arm','known','hit','unknown','hit_tx','unknown_tx','z_auc',
                  'margin_auc','sim_auc','drop_min','drop_max','confirmed_hit','confirmed_unknown',
                  'eligible_hit','eligible_unknown','opened_hit','opened_unknown','all_rank1',
                  'all_agree','accepted_hit','accepted_wrong','accepted_unknown','extra_hit',
                  'extra_wrong','extra_unknown','extra_inherited_hit','extra_inherited_unknown',
                  'initial_gain','history_gain','batch_gain','always_unknown'])
    for path in cfg['paths']:
        start=0
        always=np.ones((3,len(ids)),bool)
        for n in cfg['stages']:
            pred,s=outputs[path,n]
            with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
                assert np.array_equal(ids,f['ids']) and f['arms'].tolist()==list(ARMS)
                h=f['evidence'].reshape(len(y),4,n)[:,1]
                w=f['witness']
            with np.load(root/'osr'/f'state-{n}.npz',allow_pickle=False) as f:
                z=corroboration(h,f[f'ref_{n}'],f[f'shift_{n}'][1])
                cut=f['cuts'][-1,3]
                low,high=f[f'limits_{n}']
                u=f[f'wait_{n}'][0]
            gate=s[:,2]>=0
            old=s[:,3]>=0
            gap=margins(h,w)
            j=h.argmax(1)
            if start:
                prev=outputs[path,start][1]>=0
                tests,win,_=admission.values(h,h,start)
                entry=(win>=0)&((tests[:,1]>=cut[2,1])|(cut[2,5]==1))
                wait=gate&~prev[:,4]&~entry&(win<=0)
                eligible=wait&(z>=u)
            else:
                wait=eligible=np.zeros(len(ids),bool)
            hit=y==pred
            wrong=(y<n)&~hit
            unknown=y>=26
            for k in range(3):
                live=s[:,5+k]>=0
                assert np.all(~old|live)
                always[k]&=live
                who=w[:,k].argmax(1)
                same=gap[:,k]>0
                sim=w[np.arange(len(y)),k,j]
                extra=live&~old
                if start:
                    renewed=prev[:,5+k]&(z>=low)
                    new=(win<=0)&((z>=high)|((z>=u)&same))
                    np.testing.assert_array_equal(live,gate&(entry|renewed|new))
                    carried=extra&prev[:,5+k]
                else:
                    carried=np.zeros(len(ids),bool)
                for label,idx in [('all',np.ones(len(y),bool))]+[(d,day==d) for d in np.unique(day)]:
                    a=wait&hit&idx
                    b=wait&unknown&idx
                    jack=[auc(gap[:,k],a,b&(y!=v)) for v in np.unique(y[b])]
                    jack=[v for v in jack if v!='']
                    count=lambda flag:int((idx&flag).sum())
                    flags=[a&same,b&same,eligible&hit,eligible&unknown,
                           eligible&same&hit,eligible&same&unknown,who==y,(y<n)&same,
                           live&hit,live&wrong,live&unknown,extra&hit,extra&wrong,extra&unknown,
                           carried&hit,carried&unknown,extra&hit&(y<6),
                           extra&hit&(y>=6)&(y<start),extra&hit&(y>=start)&(start>0),
                           always[k]&unknown]
                    out.writerow([path,n,label,ARMS[k+5],count(y<n),a.sum(),b.sum(),
                                  len(set(y[a])),len(set(y[b])),auc(z,a,b),auc(gap[:,k],a,b),
                                  auc(sim,a,b),min(jack,default=''),max(jack,default=''),
                                  *map(count,flags)])
            start=n


if __name__=='__main__':
    main(sys.argv[1])

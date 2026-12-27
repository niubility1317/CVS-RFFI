"""Score-side quality stratification using only enrollment cut points; export group summaries."""
from pathlib import Path
import json
import sys
import numpy as np
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def slope(t,y,s,mask):
    """Pooled within-device slope in this subset; labels enter on the scoring side only."""
    xx,xy=0.,0.
    for label in np.unique(y[mask]):
        sel=mask&(y==label)
        x=t[sel]-t[sel].mean()
        xx+=x@x
        xy+=x@s[sel]
    return float(xy/xx) if xx>1.e-10 else None


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['candidate_conditioned'],'Only after complete R88 scores')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([v[key] for v in truth['queries']]) for key in ('id','y','day')]
    baseline=runs/(cfg['run_id'].rsplit('-r',1)[0]+'-r99')
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as g, np.load(root/'osr'/f'state-{n}.npz') as state, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head, \
             np.load(baseline/'osr'/f'pred-{n}.npz') as ref:
            require(str(head['arm'])=='neighbor' and all(str(v['split'])==sid and np.array_equal(v['ids'],ids)
                and v['names'].tolist()==truth['roster'][:n] for v in (g,head,ref)),'Mismatched panel')
            s=g['score']
            vals=g['predictive']
            pred=head['y']
            arms=g['arms'].tolist()
            cuts=state[f'levels_{n}']
            require(np.allclose(vals[:,:6],ref['predictive'],rtol=1.e-9,atol=1.e-9)
                    and np.allclose(s[:,5],ref['score'][:,-1],rtol=1.e-9,atol=1.e-9)
                    and np.array_equal(s[:,5]>=0,ref['score'][:,-1]>=0),'R99 baseline changed')
        t=vals[:,6,0]
        bins=np.searchsorted(cuts[3:],t,side='right')
        hit=pred==y
        for day in ['all',*np.unique(days)]:
            group=days==day if day!='all' else np.ones(len(y),bool)
            for level in range(5):
                subset=group&(bins==level-1) if level else group
                known,unknown=subset&(y<n),subset&(y>=n)
                k,u=weights(y,known),weights(y,unknown)
                for j in range(4,8):
                    score=s[:,j]
                    accept=score>=0
                    def auc(w):
                        return ranking(score,w/w.sum(),u,hit)['auc'] if w.sum()>0 else None
                    joint=lambda mask,w,v:float(w@v) if mask.any() else None
                    out.append(dict(n=n,day=day,level=level,arm=arms[j],known=int(known.sum()),unknown=int(unknown.sum()),
                        known_devices=len(np.unique(y[known])),unknown_devices=len(np.unique(y[unknown])),
                        clipped=int((subset&((t<cuts[1])|(t>cuts[2]))).sum()),
                        B=joint(known,k,hit),C=joint(known,k,accept),A=joint(known,k,hit&accept),
                        R=joint(unknown,u,~accept),loss=joint(known,k,hit&~accept),
                        auc=auc(k),hit_auc=auc(k*hit),miss_auc=auc(k*~hit),
                        quality_auc=ranking(-t,k,u,hit)['auc'],hit_slope=slope(t,y,score,known&hit),
                        miss_slope=slope(t,y,score,known&~hit),unknown_slope=slope(t,y,score,unknown),
                        gained=int((known&hit&accept&(s[:,5]<0)).sum()),lost=int((known&hit&~accept&(s[:,5]>=0)).sum()),
                        closed=int((unknown&~accept&(s[:,5]>=0)).sum()),opened=int((unknown&accept&(s[:,5]<0)).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

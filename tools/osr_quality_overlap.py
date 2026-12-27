"""Post-score common mistakes of the frozen quality corrections, not an operating rule."""
import sys
from pathlib import Path
import json
import numpy as np
from experiments.osr.score import weights,P0_SUBSETS
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    prefix,last=cfg['run_id'].rsplit('-r',1)
    require(last=='116','This panel is defined for R114 to R116')
    roots=[runs/(prefix+'-r'+str(i)) for i in (114,115,116)]
    for root in roots:
        status=read(root/'summary/status.json')
        require(status['complete'] and status['classifier_ref']==cfg['classifier_ref'],'Unmatched episodes')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,scene,days=[np.array([r[key] for r in truth['queries']]) for key in ('id','y','scene','day')]
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def align(f):
            require(str(f['split'])==sid and f['names'].tolist()==truth['roster'][:n]
                    and np.array_equal(f['ids'],ids),'Different R88 panel')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            align(h)
            require(str(h['arm'])=='neighbor','R88 required')
            pred=h['y']
        hit=pred==y
        scores=[]
        for i,root in enumerate(roots):
            with np.load(root/'osr'/f'pred-{n}.npz') as f:
                align(f)
                s=f['score']
                if i==0:
                    controls=s[:,4:6]
                    t=f['predictive'][:,6,0]
                require(np.isfinite(s).all() and np.allclose(s[:,4:6],controls,atol=1.e-9,rtol=1.e-9)
                        and np.array_equal(s[:,4:6]>=0,controls>=0)
                        and np.array_equal(f['predictive'][:,6,0],t),'Different controls or observations')
                scores.append(s[:,6:])
        with np.load(roots[-1]/'osr'/f'state-{n}.npz') as state:
            bins=np.searchsorted(state[f'levels_{n}'][3:],t,side='right')
        groups={'all':np.ones(len(y),bool)}
        groups.update({v:scene==v for v in P0_SUBSETS if v!='all'})
        groups.update({str(v):days==v for v in np.unique(days)})
        groups.update({f'quality_{i+1}':bins==i for i in range(4)})
        common=controls[:,1]>=0
        for name,table in [('R99_quality',np.column_stack([controls[:,1],*scores])),
                           ('R67_R99_quality',np.column_stack([controls,*scores]))]:
            can=table.max(1)>=0
            forced=table.min(1)>=0
            for group,mask in groups.items():
                kn,un=mask&(y<n),mask&(y>=n)
                k,u=weights(y,kn),weights(y,un)
                loss=float(k@(hit&~can))
                c,r=float(k@can),float(u@~forced)
                out.append(dict(n=n,subset=group,family=name,columns=table.shape[1],
                    known=int(kn.sum()),unknown=int(un.sum()),hits=int((mask&hit).sum()),
                    missed_correct=int((mask&hit&~common).sum()),missed_all=int((mask&hit&~can).sum()),
                    unknown_accepted=int((un&common).sum()),unknown_all=int((un&forced).sum()),
                    known_always_rejected=int((kn&~can).sum()),C_max=c if kn.any() else None,
                    A_max=float(k@(hit&can)) if kn.any() else None,R_max=r if un.any() else None,
                    loss_min=loss if kn.any() else None,
                    excluded=bool(c<.9-1.e-12 or r<.9-1.e-12 or loss>.02+1.e-12) if kn.any() and un.any() else None))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

"""Post-score outer bounds for arbitrary per-packet nonnegative scaling of the R99 increment."""
import sys
from pathlib import Path
import json
import numpy as np
from experiments.osr.score import weights,P0_SUBSETS
from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Require complete R88 scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,scenes,days=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','scene','day')]
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(str(head['arm'])=='neighbor' and all(np.array_equal(g['ids'],ids)
                    and str(g['split'])==sid and g['names'].tolist()==truth['roster'][:n] for g in (f,head)),
                    'Inconsistent R88 attribution')
            require(f['arms'][4:6].tolist()==['exact_offset','linear_link'],'Expected R67 and R99')
            s=f['score']
            hit=y==head['y']
        b,x=s[:,4],s[:,5]
        if cfg['predictive_model']=='named_contamination':
            require(((s[:,6:]>=np.minimum(b,x)[:,None]-1.e-9)&
                    (s[:,6:]<=np.maximum(b,x)[:,None]+1.e-9)).all(),'Non-attenuating correction')
        for group in [*P0_SUBSETS,*np.unique(days)]:
            mask=np.ones(len(y),bool) if group=='all' else (scenes==group)|(days==group)
            known,unknown=mask&(y<n),mask&(y>=n)
            k,u=weights(y,known),weights(y,unknown)
            require(k.any() and u.any(),'Empty population')
            for family,possible,forced in [
                    ('bounded',(b>=0)|(x>=0),(b>=0)&(x>=0)),
                    ('nonnegative',(b>=0)|(x>b),(b>=0)&(x>=b))]:
                loss=float(k@(hit&~possible))
                c,r=float(k@possible),float(u@~forced)
                out.append(dict(n=n,subset=str(group),family=family,
                    known=int(known.sum()),unknown=int(unknown.sum()),hits=int((known&hit).sum()),
                    never_known=int((known&~possible).sum()),never_correct=int((known&hit&~possible).sum()),
                    always_unknown=int((unknown&forced).sum()),C_max=c,A_max=float(k@(hit&possible)),R_max=r,
                    loss_min=loss,excluded=bool(c<.9-1.e-12 or r<.9-1.e-12 or loss>.02+1.e-12)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

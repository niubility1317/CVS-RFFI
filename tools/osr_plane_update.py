"""Post-score test of coverage, old-name contraction and agreement with R88."""
import json
import sys
from pathlib import Path
import numpy as np
from experiments.pamf_phase2_practical.io import read,require
from experiments.osr.score import ranking,weights


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    status=read(root/'summary/status.json')
    require(status['complete'] and status['classifier_ref']==cfg['classifier_ref']
            and status['primary'] in ('plane_margin','pair_spread','rank_vote'),'Need scored directional verifier')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids,y,days=[np.array([v[k] for v in truth['queries']]) for k in ('id','y','day')]
    idx=np.arange(len(y))
    prev=0
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            require(all(str(x['split'])==sid and np.array_equal(x['ids'],ids) and
                        x['names'].tolist()==truth['roster'][:n] for x in (f,h))
                    and str(h['arm'])=='neighbor','Wrong R88 panel')
            pred=h['y']
            z=f['predictive'][:,6:]
            yes=f['score'][:,-2:]>=0
            require(z.shape==(len(y),2,n) and np.isfinite(z).all(),'Missing local responses')
            if status['primary']!='rank_vote':
                require(np.array_equal(z[:,0]>=0,z[:,1]>=0) and (z.max(2)>=0).all(),
                        'Mismatch between the two directional signs')
            for j,arm in enumerate(f['arms'][-2:].tolist()):
                scores=z[:,j]
                peak=scores.max(1)
                chosen=scores[idx,pred]
                if prev:
                    delta=scores[:,:prev]-prior[:,j]
                    if status['primary'] in ('plane_margin','rank_vote'):
                        require(delta.max()<=1.e-8,'Old raw inclusion increased')
                for day in ('all',*np.unique(days)):
                    group=days==day if day!='all' else np.ones(len(y),bool)
                    u=weights(y,group&(y>=n))
                    for role,mask in [('known',y<n),('hit',y==pred),('miss',(y<n)&(y!=pred)),
                                      ('unknown',y>=n),('permanent',y>=cfg['stages'][-1]),('all',np.ones(len(y),bool))]:
                        sel=mask&group
                        known=sel&(y<n)
                        stat=dict(n=n,arm=arm,day=day,role=role,count=int(sel.sum()),
                            no_winner=int((sel&(peak<0)).sum()),no_winner_pass=int((sel&(peak<0)&yes[:,j]).sum()),
                            same_name=int((chosen[sel]>=0).sum()),known_count=int(known.sum()),
                            correct_side=int((scores[known,y[known]]>=0).sum()),
                            same_accepted=int(((chosen>=0)&yes[:,j]&sel).sum()),
                            other_accepted=int(((chosen<0)&yes[:,j]&sel).sum()),
                            peak_auc=ranking(peak,weights(y,known),u,y==pred)['auc'])
                        change=dict(previous=prev,compared=0,lower=0,higher=0,same=0,
                                    reopened=0,reopened_lower=0,closed=0,closed_lower=0)
                        if prev:
                            fixed=(pred==old_name)&sel
                            reopened=fixed&yes[:,j]&~old_yes[:,j]
                            closed=fixed&~yes[:,j]&old_yes[:,j]
                            reduced=delta[idx,old_name]<-1.e-8
                            change.update(compared=int(delta[sel].size),lower=int((delta[sel]<-1.e-8).sum()),
                                higher=int((delta[sel]>1.e-8).sum()),same=int(fixed.sum()),
                                reopened=int(reopened.sum()),reopened_lower=int((reopened&reduced).sum()),
                                closed=int(closed.sum()),closed_lower=int((closed&reduced).sum()))
                        out.append({**stat,**change})
        prev,prior,old_name,old_yes=n,z,pred,yes
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

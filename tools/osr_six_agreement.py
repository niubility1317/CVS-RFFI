"""Score-only agreement across six matched verification cues for each frozen R88 name."""
from pathlib import Path
import sys
import json
import numpy as np

from experiments.pamf_phase2_practical.io import read,require


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Independent scores required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    names=np.array(truth['roster'])
    days=np.array([v['day'] for v in truth['queries']])
    result=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(h['ids'],ids) and np.array_equal(h['names'],names[:n])
                        for h in (f,head)),'Inconsistent episodes')
            pred=head['y']
            z=f['predictive']
            require(z.shape==(len(ids),6,n),'Expected six independent columns')
            direct=z[np.arange(len(ids)),:,pred]
            score=f['score']
        g=np.flatnonzero(y==pred)
        u=np.flatnonzero(y>=n)
        a,b=np.nonzero(pred[g,None]==pred[None,u])
        a,b=g[a],u[b]
        joint=direct[a]-direct[b]
        wins=(joint>0).sum(1)
        earlier=joint[:,:2].mean(1)>0
        linked=joint.mean(1)>0
        final=score[a,7]>score[b,7]
        for day in ['all',*np.unique(days)]:
            matched=(days[a]==day)&(days[b]==day) if day!='all' else np.ones(len(a),bool)
            groups={'all':matched}
            if n==26:
                for x,c in sorted(set(zip(y[b],pred[b]))):
                    groups[names[x]+'/'+names[c]]=matched&(y[b]==x)&(pred[b]==c)
            for group,m in groups.items():
                if not m.any():
                    continue
                freq=np.bincount(wins[m],minlength=7)
                count=lambda x:int((m&x).sum())
                # Concordance rates on the same physical pair, without assuming pairs are independent.
                indicators=(joint[m]>0).astype(float)
                agreement=(indicators.T@indicators+(1.-indicators).T@(1.-indicators))/m.sum()
                p,q=np.triu_indices(6,1)
                result.append(dict(n=n,day=day,group=group,pairs=int(m.sum()),
                    **{'wins_'+str(i):int(v) for i,v in enumerate(freq)},ties=int((joint[m]==0).any(1).sum()),
                    all_wrong_76=count(np.all(joint[:,:2]<=0,axis=1)),all_wrong_85=count(np.all(joint[:,:4]<=0,axis=1)),
                    all_wrong_86=count(np.all(joint<=0,axis=1)),
                    mean_recovered=count(~earlier&linked),mean_lost=count(earlier&~linked),
                    rescued_by_final=count((wins==0)&final),lost_by_final=count((wins==6)&~final),
                    agree_mean=float(agreement[p,q].mean()),agree_76=float(agreement[0,1]),
                    agree_85=float(agreement[2,3]),agree_86=float(agreement[4,5])))
    return result


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

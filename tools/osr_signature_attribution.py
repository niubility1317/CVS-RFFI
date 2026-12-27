"""Compare expected and observed enrollment signatures without fitting query decisions."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import rankdata
from experiments.osr.angular_signature import evidence
from experiments.pamf_phase2_practical.io import read,require


def auc(a,b):
    return float((rankdata(np.r_[a,b])[:len(a)].mean()-(len(a)+1)/2)/len(b))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Complete angular scores required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'state-{n}.npz') as model, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r82'/'osr'/f'pred-{n}.npz') as old, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(g['ids'],ids) and g['names'].tolist()==truth['roster'][:n]
                        for g in (f,old,head)),'Mismatched support or query order')
            require(np.array_equal(f['predictive'],old['predictive']) and
                    np.allclose(f['score'][:,5],old['score'][:,7],rtol=1e-9,atol=1e-10) and
                    np.array_equal(f['score'][:,5]>=0,old['score'][:,7]>=0),'Inconsistent R82')
            hit=head['y']==y
            params=model[f'sig_model_{n}']
            z=evidence(f['predictive'],params)
            vec=z[:,0]
            scores=f['score'][:,5:]
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            k=np.flatnonzero(sel&(y<n))
            u=np.flatnonzero(sel&(y>=n))
            h=np.flatnonzero(sel&hit)
            for j,key in enumerate(('double_center','angular_spike','angular_signature')):
                a=z[:,j]
                win=a.argmax(1)
                val=a.max(1)
                counts=np.bincount(win[u],minlength=n)
                own=a[k,y[k]]
                accepted=scores[:,j]>=0
                before=scores[:,0]>=0
                if j==0:
                    means=np.eye(n)-1./n
                else:
                    means=params[1+(j-1)*n:1+j*n]
                t=means[y[k]]
                energy=(t*t).sum(1)
                response=(t*vec[k]).sum(1)
                cos=response/np.maximum(np.linalg.norm(t,axis=1)*np.linalg.norm(vec[k],axis=1),1.e-12)
                out.append(dict(n=n,day=day,arm=key,
                    true_top=float((win[k]==y[k]).mean()),true_auc=auc(own,val[u]),
                    standalone_auc=auc(val[k],val[u]),hit_auc=auc(val[h],val[u]),
                    beta=float(response.sum()/energy.sum()),mean_cos=float(cos.mean()),
                    positive_true=float((own>0).mean()),positive_unknown=float((val[u]>0).mean()),
                    leader=truth['roster'][counts.argmax()],leader_count=int(counts.max()),
                    prevented=int((before[u]&~accepted[u]).sum()),introduced=int((~before[u]&accepted[u]).sum()),
                    lost=int((before[h]&~accepted[h]).sum()),recovered=int((~before[h]&accepted[h]).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

"""Is the true alternative necessary? Post-score, fixed-length leave-one-name ranking diagnostic."""
import sys
from pathlib import Path
import json
import numpy as np
from scipy.special import logsumexp
from experiments.osr.score import weights,ranking
from experiments.pamf_phase2_practical.io import read,require


def leave_one(x):
    n=x.shape[1]
    if n<2 or not np.isfinite(x).all():
        raise ValueError('Need at least two finite alternatives')
    return logsumexp(np.where(np.eye(n,dtype=bool),-np.inf,x[:,None,:]),axis=2)-np.log(n-1)


def compare(a,b,wa,wb):
    """Rows have packet mass, columns share that mass over all possible removals."""
    x=np.r_[a.ravel(),b.ravel()]
    k=np.repeat(wa/a.shape[1],a.shape[1])
    u=np.repeat(wb/b.shape[1],b.shape[1])
    return ranking(x,np.r_[k,np.zeros_like(u)],np.r_[np.zeros_like(k),u],np.ones(len(x),bool))['auc']


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    run=runs/cfg['run_id']
    status=read(run/'summary/status.json')
    require(status['complete'] and status['primary']=='direct_change','Only scored R100')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    days=np.array([r['day'] for r in truth['queries']])
    out=[]
    rows=np.arange(len(y))
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        with np.load(run/'osr'/f'choices-{n}.npz') as g,np.load(run/'osr'/f'pred-{n}.npz') as p, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as f:
            require(all(np.array_equal(r['ids'],ids) and str(r['split'])==sid and
                        r['names'].tolist()==truth['roster'][:n] for r in (g,p,f)) and
                    str(f['arm'])=='neighbor','Unmatched frozen tables')
            head=f['y']
            table=g['claims']
            require(np.array_equal(p['score'][:,5:],table[rows,head]),'Changed nominated scores')
            arms=p['arms'][6:]
        keep=np.arange(n)!=head[:,None]
        names=np.broadcast_to(np.arange(n),keep.shape)[keep].reshape(len(y),n-1)
        for arm,field in zip(arms,table.transpose(2,0,1)[1:],strict=True):
            alt=2.*field[keep].reshape(len(y),n-1)
            evidence=logsumexp(alt,axis=1)-np.log(n-1)
            after=leave_one(alt)
            for day in ('all',*np.unique(days)):
                sel=days==day if day!='all' else np.ones(len(y),bool)
                k=weights(y,sel&(y<n))
                miss=sel&(y<n)&(head!=y)
                u=sel&(y>=n)
                wa=k[miss]/k[miss].sum()
                wb=weights(y,u)[u]
                remove=(names[miss]==y[miss,None])
                require((remove.sum(1)==1).all(),'Missing alternative')
                no_true=after[miss][remove][:,None]
                actual=compare(evidence[miss,None],evidence[u,None],wa,wb)
                random=compare(after[miss],after[u],wa,wb)
                erased=compare(no_true,after[u],wa,wb)
                share=np.exp(alt[miss][remove]-logsumexp(alt[miss],axis=1))
                out.append(dict(n=n,day=day,arm=arm,miss=int(miss.sum()),unknown=int(u.sum()),
                                original=actual,random_removal=random,true_removal=erased,
                                true_effect_pp=100*(random-erased),true_share=wa@share,chance=1./(n-1)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

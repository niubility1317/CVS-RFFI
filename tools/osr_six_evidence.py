"""Analyze shared and independent maxima of the six observable fields, after scoring."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.stats import rankdata
from experiments.pamf_phase2_practical.io import read,require


def auc(p,q):
    return float((rankdata(np.r_[p,q])[:len(p)].mean()-(len(p)+1)/2)/len(q))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Scored records required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    day=np.array([v['day'] for v in truth['queries']])
    rows=[]
    for n in cfg['stages']:
        def align(v):
            require(np.array_equal(v['ids'],ids) and v['names'].tolist()==truth['roster'][:n],'Wrong order')
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            align(f)
            align(head)
            pred=head['y']
            z=f['predictive']
            s=f['score']
        err={}
        for j,num in enumerate((76,85,86)):
            previous=runs/f'20261226-phase2-osr-continual-wisig-s2026092701-r{num}'
            st=read(previous/'summary/status.json')
            require(st['complete'] and st['classifier_ref']==cfg['classifier_ref'],'Unmatched run')
            with np.load(previous/'osr'/f'pred-{n}.npz') as old:
                align(old)
                err['difference_'+str(num)]=float(np.max(np.abs(old['predictive']-z[:,2*j:2*j+2])))
                if num==76:
                    require(np.array_equal(s[:,5]>=0,old['score'][:,7]>=0),'Changed R76 decisions')
        direct=z.mean(1)
        agree=z.argmax(2)
        unanimous=(agree==agree[:,0,None]).all(1)
        free=z.max(2).mean(1)
        linked=direct.max(1)
        gap=free-linked
        require(np.all(gap>=-1.e-12) and np.all(abs(gap[unanimous])<1.e-12),'Impossible peak gap')
        for label in ('all',*np.unique(day)):
            mask=day==label if label!='all' else np.ones(len(y),bool)
            k=mask&(y<n)
            u=mask&(y>=n)
            h=mask&(pred==y)
            matches=(pred[h,None]==pred[None,u])
            for key,x,r in [('r76',z[:,:2].mean(1).max(1),s[:,5]),('free',free,s[:,6]),('linked',linked,s[:,7])]:
                accept=r>=0
                origin=s[:,5]>=0
                diff=(r[h,None]-r[None,u])[matches]
                rows.append(dict(n=n,day=label,arm=key,pairs=len(diff),peak_auc=auc(x[k],x[u]),
                    within=float(np.mean(diff>0)+.5*np.mean(diff==0)),
                    top6=float((direct[k].argmax(1)==y[k]).mean()),
                    known_gap=float(gap[k].mean()),unknown_gap=float(gap[u].mean()),
                    correct_gap=float(gap[h].mean()),gap_auc=auc(-gap[k],-gap[u]),
                    unanimous_known=int((k&unanimous).sum()),unanimous_unknown=int((u&unanimous).sum()),
                    unanimous_errors=int((u&accept&unanimous).sum()),
                    prevented=int((u&origin&~accept).sum()),introduced=int((u&~origin&accept).sum()),
                    lost=int((h&origin&~accept).sum()),recovered=int((h&~origin&accept).sum()),**err))
    return rows


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

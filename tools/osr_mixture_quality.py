"""Truth-side audit of the two enrollment-derived terms and paired decision changes."""
from pathlib import Path
import sys
import json
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata
from experiments.osr.named_proxy import rivals
from experiments.osr.named_mixture import log_components
from experiments.pamf_phase2_practical.io import read,require


def auc(p,q):
    return float((rankdata(np.r_[p,q])[:len(p)].mean()-(len(p)+1)/2)/len(q))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Scored records only')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'state-{n}.npz') as st, \
             np.load(runs/'20261226-phase2-osr-continual-wisig-s2026092701-r91'/'osr'/f'pred-{n}.npz') as ref, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as h:
            require(all(np.array_equal(g['ids'],ids) and g['names'].tolist()==truth['roster'][:n]
                        for g in (f,ref,h)),'Unpaired records')
            pred=h['y']
            v=f['predictive'].mean(1)
            s=f['score']
            require(np.allclose(s[:,6],ref['score'][:,7]) and
                    np.array_equal(s[:,6]>=0,ref['score'][:,7]>=0),'Changed pooled known control')
            rule=st[f'components_{n}']
        select=np.arange(len(y)),pred
        x=np.column_stack((v[select],rivals(v)[select]))
        logs=log_components(x,rule)
        llr=np.logaddexp.reduce(logs,axis=1)
        q=softmax(logs,axis=1)[:,1]
        require(np.allclose(s[:,7],s[:,4]+np.tanh(.5*llr)),'Invalid selected mixture')
        old,now=(s[:,6:]>=0).T
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            u=sel&(y>=n)
            for name,mask in [('hit',pred==y),('miss',(y<n)&(pred!=y)),('unknown',y>=n)]:
                m=sel&mask
                out.append(dict(n=n,day=day,role=name,records=int(m.sum()),prior_hit=float(rule[0,3]),
                    hit_direct=float(rule[0,0]),hit_rival=float(rule[0,1]),
                    miss_direct=float(rule[1,0]),miss_rival=float(rule[1,1]),
                    miss_share=float(q[m].mean()),miss_dominant=int((q[m]>.5).sum()),
                    major_auc=auc(logs[m,0],logs[u,0]) if name!='unknown' else None,
                    minor_auc=auc(logs[m,1],logs[u,1]) if name!='unknown' else None,
                    mixed_auc=auc(llr[m],llr[u]) if name!='unknown' else None,
                    before=int((m&old).sum()),after=int((m&now).sum()),
                    opened=int((m&~old&now).sum()),closed=int((m&old&~now).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

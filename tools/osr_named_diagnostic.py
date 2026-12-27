"""Evaluate named verification against the autonomous route after predictions are fixed."""
from pathlib import Path
import json
import sys
import numpy as np
from scipy.stats import rankdata
from experiments.pamf_phase2_practical.io import read,require


def auc(x,a,b):
    u=x[a]
    v=x[b]
    return float((rankdata(np.r_[u,v])[:len(u)].mean()-(len(u)+1)/2)/len(v))


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    st=read(root/'summary/status.json')
    require(st['complete'] and st['candidate_conditioned'],'Scored named decisions required')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    out=[]
    reference=cfg['branch_ref'] if cfg['predictive_model']=='named_support' else '20261226-phase2-osr-continual-wisig-s2026092701-r89'
    if cfg['predictive_model']=='named_cost':
        reference='20261226-phase2-osr-continual-wisig-s2026092701-r92'
    if cfg['predictive_model'] in ('named_overlap','named_scatter','named_views'):
        reference='20261226-phase2-osr-continual-wisig-s2026092701-r91'
    with np.load(root/'osr'/f"pred-{cfg['stages'][0]}.npz") as first:
        joint=first['arms'][5]=='joint_pair'
        linear=first['arms'][5]=='linear_link'
    if linear:
        reference='20261226-phase2-osr-continual-wisig-s2026092701-r99'
    if joint:
        reference='20261226-phase2-osr-continual-wisig-s2026092701-r96'
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'choices-{n}.npz') as g, \
             np.load(runs/reference/'osr'/f'pred-{n}.npz') as control, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(v['ids'],ids) and v['names'].tolist()==truth['roster'][:n]
                        for v in (head,control,g,f)),'Mismatched registration')
            pred=head['y']
            s=f['score']
            option=g['claims']
            require('y' not in g and 'logits' not in g and np.array_equal(s[:,-option.shape[2]:],option[np.arange(len(y)),pred])
                    and np.array_equal(s[:,5]>=0,control['score'][:,7]>=0),'Different candidate binding')
            if cfg['predictive_model']=='named_cost':
                require(np.allclose(s[:,5],control['score'][:,7],rtol=1e-10,atol=1e-10)
                        and (s[:,6]>=s[:,5]-1.e-10).all(),'Changed original mixture or cost direction')
            if cfg['predictive_model'] in ('named_overlap','named_scatter','named_views'):
                require(np.allclose(s[:,5],control['score'][:,7],rtol=1e-10,atol=1e-10),
                        'Changed proxy pair scores')
            if linear:
                require(np.allclose(s[:,5],control['score'][:,7],rtol=1e-10,atol=1e-10),
                        'Changed R99 linear control')
            if joint:
                require(np.allclose(s[:,5],control['score'][:,7],rtol=1e-10,atol=1e-10),
                        'Changed joint control')
                if cfg['predictive_model']=='named_link':
                    require((np.diff(np.abs(s[:,5:]-s[:,4:5]),axis=1)>=-1.e-12).all(),'Wrong link order')
                elif cfg['predictive_model']=='named_direct':
                    require(np.allclose(s[:,5],s[:,4]+np.tanh(s[:,6])),'Changed current likelihood')
                    if n==cfg['stages'][0]:
                        require(np.array_equal(s[:,6],s[:,7]),'Nonzero first-step change')
                elif cfg['predictive_model']=='named_pool':
                    require((option[:,:,1]==option[:,:1,1]).all(),'Uniform score depends on name')
                elif cfg['predictive_model'] in ('named_change','named_age') and n==cfg['stages'][0]:
                    require((s[:,5:]==s[:,5:6]).all(),'Changed initial library')
            if cfg['predictive_model']=='named_tail':
                require((s[:,6]<=s[:,5]+1.e-10).all() and (s[:,7]>=s[:,6]-1.e-10).all(),
                        'Tail direction failed')
            winner=f['predictive'][:,:2].mean(1).argmax(1)
            arms=f['arms'].tolist()
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            h=sel&(y==pred)
            m=sel&(y<n)&~h
            u=sel&(y>=n)
            pairs=pred[h,None]==pred[None,u]
            base=s[:,5]>=0
            agree=pred==winner
            for j in range(4,8):
                r=s[:,j]
                yes=r>=0
                diff=(r[h,None]-r[None,u])[pairs]
                count=lambda a:int(a.sum())
                out.append(dict(n=n,day=day,arm=arms[j],hit=count(h),miss=count(m),unknown=count(u),
                    hit_agree=count(h&agree),miss_agree=count(m&agree),unknown_agree=count(u&agree),
                    pairs=diff.size,within=float((diff>0).mean()+.5*(diff==0).mean()),
                    hit_auc=auc(r,h,u),miss_auc=auc(r,m,u),hit_kept=count(h&yes),
                    wrong_kept=count(m&yes),unknown_kept=count(u&yes),
                    hit_lost=count(h&base&~yes),hit_back=count(h&~base&yes),
                    wrong_saved=count(m&base&~yes),wrong_added=count(m&~base&yes),
                    prevented=count(u&base&~yes),introduced=count(u&~base&yes),
                    hit_lost_agree=count(h&agree&base&~yes),prevented_agree=count(u&agree&base&~yes)))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

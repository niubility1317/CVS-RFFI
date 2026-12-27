"""Compare enrollment-only template propensity and realized false matches after scoring."""
import json
import sys
from pathlib import Path

import numpy as np
from experiments.osr.template_density import log_ratios
from experiments.pamf_phase2_practical.io import read, require


def calculate(cfg):
    root=Path.cwd().parents[1]/'runs'/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Blind predictions required')
    truth=read(root.parent/cfg['reference_run']/'private/truth.json')
    ids=np.array([q['id'] for q in truth['queries']])
    y=np.array([q['y'] for q in truth['queries']])
    days=np.array([q['day'] for q in truth['queries']])
    out=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'state-{n}.npz') as d:
            stats,alpha,rule=[d[f'{key}_{n}'] for key in ('donor','alpha','density')]
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root.parent/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as b, \
             np.load(root.parent/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as a:
            require(all(np.array_equal(ids,t['ids']) for t in (a,b,f)),'Wrong physical order')
            s=f['score']
            z=f['predictive']
            hit=a['y']==y
            require(np.allclose(b['score'][:,7],s[:,5],atol=1.e-9,rtol=0.) and
                    np.array_equal(b['score'][:,7]>=0,s[:,5]>=0),'Previous partial score mismatch')
        agree=(z[:,0].argmax(1)==z[:,1].argmax(1))
        lead=z.mean(1).argmax(1)
        probability=log_ratios(z,rule)
        for day in ('all',*np.unique(days)):
            mask=(days==day) if day!='all' else np.ones(len(y),bool)
            for i,tx in enumerate(truth['roster'][:n]):
                neg=mask&(y>=n)
                best=neg&agree&(lead==i)
                pos=mask&(y==i)
                a=dict(n=n,day=day,tx=tx,held_wins=int(stats[i,4]),
                       alpha_true=float(alpha[0]),alpha_other=float(alpha[1]),
                       true_band=float(stats[i,0]),true_latent=float(stats[i,1]),
                       other_band=float(stats[i,2]),other_latent=float(stats[i,3]),
                       true_shift=float(z[pos,:,i].mean()-stats[i,:2].mean()),
                       other_shift=float(z[neg,:,i].mean()-stats[i,2:4].mean()),
                       agree_unknown=int(best.sum()),linked_false=int((best&(s[:,5]>=0)).sum()),
                       linked_correct=int((pos&hit&(s[:,5]>=0)).sum()))
                for j,label in enumerate(('global','local')):
                    accepted=s[:,6+j]>=0
                    a[label+'_false']=int((best&accepted).sum())
                    a[label+'_correct']=int((pos&hit&accepted).sum())
                    a[label+'_leader']=int((neg&accepted&(probability[:,j].argmax(1)==i)).sum())
                out.append(a)
    return out


if __name__=='__main__':
    print(json.dumps(calculate(read(sys.argv[1])),allow_nan=False))

"""Independent inspection of support-only kernel weights and conditional rank changes."""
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
    require(read(root/'summary/status.json')['complete'],'Need independent scores')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    for n in cfg['stages']:
        with np.load(root/'osr'/f'pred-{n}.npz') as f, \
             np.load(root/'osr'/f'state-{n}.npz') as state, \
             np.load(runs/cfg['branch_ref']/'osr'/f'pred-{n}.npz') as back, \
             np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            require(all(np.array_equal(v['ids'],ids) and v['names'].tolist()==truth['roster'][:n]
                        for v in (f,back,head)),'Mismatched records')
            z=f['predictive']
            s=f['score']
            require(np.array_equal(z,back['predictive']) and np.allclose(s[:,5],back['score'][:,7])
                    and np.array_equal(s[:,5]>=0,back['score'][:,7]>=0),'Changed R87 control')
            pred=head['y']
            weights=np.vstack((np.full(6,1/6.),state[f'align_{n}']))
        for day in ['all',*np.unique(days)]:
            sel=days==day if day!='all' else np.ones(len(y),bool)
            good=np.flatnonzero(sel&(y==pred))
            unk=np.flatnonzero(sel&(y>=n))
            k=sel&(y<n)
            a,b=np.nonzero(pred[good,None]==pred[None,unk])
            a,b=good[a],unk[b]
            prior=s[:,5]>=0
            for j,key in enumerate(('six_linked','align_direct','align_joint')):
                w=weights[j]
                v=np.einsum('i,qit->qt',w,z)
                direct=v[np.arange(len(y)),pred]
                peak=v.max(1)
                dv=direct[a]-direct[b]
                score=s[:,j+5]
                ds=score[a]-score[b]
                accept=score>=0
                if j==0:
                    original=dv
                out.append(dict(n=n,day=day,arm=key,
                    **dict(zip(('band','pamf','repeat','tail','magnitude','complex'),w,strict=True)),
                    active=int((w>0).sum()),effective=float(1./(w@w)),pairs=len(a),
                    true_top=float((v[k].argmax(1)==y[k]).mean()),peak_auc=auc(peak[k],peak[unk]),
                    direct=float(np.mean(dv>0)+.5*np.mean(dv==0)),
                    direct_won=int(((original<0)&(dv>0)).sum()),direct_lost=int(((original>0)&(dv<0)).sum()),
                    final=float(np.mean(ds>0)+.5*np.mean(ds==0)),prevented=int((prior[unk]&~accept[unk]).sum()),
                    introduced=int((~prior[unk]&accept[unk]).sum()),lost=int((prior[good]&~accept[good]).sum()),
                    recovered=int((~prior[good]&accept[good]).sum())))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

"""Only aggregate necessity bounds; proposal names are frozen, never true or selected labels."""
import json
from pathlib import Path
import sys
import numpy as np

from experiments.pamf_phase2_practical.io import read,require
from tools.osr_dominance import conflicts,certificates


def evaluate(cfg):
    runs=Path.cwd().parents[1]/'runs'
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([v['id'] for v in truth['queries']])
    y=np.array([v['y'] for v in truth['queries']])
    days=np.array([v['day'] for v in truth['queries']])
    out=[]
    require(cfg['predictive_model']=='phase_anchor','R86 diagnostic only')
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def aligned(f):
            require(np.array_equal(f['ids'],ids) and f['names'].tolist()==truth['roster'][:n] and
                    str(f['split'])==sid,'Changed roster or query IDs')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            aligned(head)
            require(str(head['arm'])=='neighbor','Wrong R88 classifier')
            pred=head['y']
        margins=[]
        direct=[]
        peaks=[]
        for num in (67,*range(70,87)):
            folder=runs/f'20261226-phase2-osr-continual-wisig-s2026092701-r{num}'
            st=read(folder/'summary/status.json')
            require(st['complete'] and (num==67 or st['classifier_ref']==cfg['classifier_ref']),
                    'Unmatched score series')
            with np.load(folder/'osr'/f'pred-{n}.npz') as f:
                aligned(f)
                margins.append(f['score'])
                if num==76:
                    first=[f['evidence'][:,n:2*n],*f['witness'].transpose(1,0,2)]
                if num in (76,85,86):
                    for vec in f['predictive'].transpose(1,0,2):
                        direct.append(vec[np.arange(len(ids)),pred])
                        peaks.append(vec.max(1))
        joint=np.column_stack(margins)
        basic=np.column_stack([v[np.arange(len(ids)),pred] for v in first]+direct[:2])
        raw=np.column_stack([basic,*direct[2:]])
        for day in ['all',*np.unique(days)]:
            mask=days==day if day!='all' else np.ones(len(ids),bool)
            require(len(np.unique(np.bincount(y[mask])))==1,'Class weights differ')
            k=mask&(y<n)
            u=mask&(y>=n)
            hit=pred[k]==y[k]
            for label,s in [('margins',joint),('direct_base',basic),('direct_extended',raw),
                            ('margins_peaks',np.column_stack([joint,*peaks])),
                            ('margins_direct_base',np.column_stack((joint,basic))),
                            ('margins_direct_extended',np.column_stack((joint,raw)))]:
                require(np.isfinite(s).all(),'Nonfinite input')
                edges=conflicts(s[k],s[u])&(pred[k,None]==pred[None,u])
                count,hits,bound,a,b,c,flow=certificates(edges,hit)
                out.append(dict(n=n,day=day,family=label,columns=s.shape[1],
                    edges=int(edges.sum()),disjoint=count,disjoint_correct=hits,
                    known_limit=int(k.sum())//10,loss_limit=int(k.sum())//50,unknown_limit=int(u.sum())//10,
                    lower=int(bound),cost_known=a,cost_loss=b,cost_unknown=c,flow=flow))
    return out


if __name__=='__main__':
    print(json.dumps(evaluate(read(sys.argv[1])),allow_nan=False))

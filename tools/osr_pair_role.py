"""Paired post-score decomposition. Query labels are never used in registration."""
import csv
import sys
import numpy as np
from scipy.special import softmax
from scipy.stats import rankdata

from experiments.osr.pair_interaction import ARMS
from experiments.osr import identity_mixture as mix, pair_interaction as gate
from experiments.pamf_phase2_practical.io import read
from experiments.pamf_phase2_practical.scalr_pilot import runtime


def auc(s,a,b):
    n,m=int(a.sum()),int(b.sum())
    if not n or not m:
        return ''
    return (rankdata(np.r_[s[a],s[b]])[:n].sum()-n*(n+1)/2)/(n*m)


def projected(table):
    """Least-squares form of the hollow interaction matrix."""
    n=len(table)
    i,j=np.triu_indices(n,1)
    endpoints=np.eye(n)[i]+np.eye(n)[j]
    effect=np.linalg.lstsq(endpoints,table[i,j],rcond=None)[0]
    matrix=table-effect[:,None]-effect[None,:]
    np.fill_diagonal(matrix,0.)
    np.testing.assert_allclose(matrix.sum(1),0.,atol=1.e-10)
    return matrix


def contrast(mass):
    pos,neg=mass
    n=len(pos)
    return np.log((pos+n**-3)/(neg+n**-3))


def leave_probe_out(held):
    n=held.shape[1]
    eye=np.eye(n,dtype=bool)
    p=softmax(np.where(eye[None,None,:,:],-np.inf,held[:,:,None,:]),axis=-1)
    for i in range(n):
        use=np.arange(n)!=i
        pos=p[:,use][:,~eye[use]].reshape(-1,n)
        neg=p[:,use][:,eye[use]].reshape(-1,n)
        assert len(pos)==5*(n-1)**2 and len(neg)==5*(n-1)
        yield i,use,((pos.T@pos)/len(pos),(neg.T@neg)/len(neg))


def alternatives(held,original):
    # This is a diagnostic of the fixed score table, not full system retraining.
    full=projected(contrast(original))
    for i,use,mass in leave_probe_out(held):
        outer=contrast(mass)
        restricted=outer[use][:,use]
        joint=gate.moments(held[:,use][:,:,use])
        yield i,use,dict(mask=full[use][:,use],
                         rows=projected(outer)[use][:,use],
                         center=projected(restricted),
                         joint=projected(contrast(joint)))


def main(config):
    cfg,_,root=runtime(config)
    assert cfg['verifier']=='pair_interaction' and read(root/'summary/status.json')['complete']
    out=csv.writer(sys.stdout,lineterminator='\n')
    out.writerow(['n','subset','omit_index','arm','known','pseudo','fixed','pseudo_auc',
                  'fixed_auc','gap','pseudo_vs_fixed','delta_pseudo','delta_fixed','delta_gap'])
    for n in cfg['stages']:
        model=gate.Membership.load(root/'osr'/f'state-{n}.npz')
        state=model.gate
        held=mix.observations(state.x,state.params['table'])[...,0]
        original=state.params[f'pair_{n}']
        np.testing.assert_allclose(gate.moments(held),original,atol=1e-10)
        diagnostics=list(alternatives(held,original))
        with np.load(root/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            assert tuple(f['arms'])==ARMS
            ids=f['ids']
            h=f['evidence'].reshape(len(ids),4,n)[:,1]
        index={v['id']:v for v in read(root.parent/cfg['reference_run']/'private/truth.json')['queries']}
        assert len(ids)==len(index)==1728 and set(ids)==set(index)
        y,day=(np.array([index[i][k] for i in ids]) for k in ('y','day'))
        for i,use,matrices in diagnostics:
            p=softmax(h[:,use],axis=1)
            vector={name:((p@G)*p).sum(1) for name,G in matrices.items()}
            for label,idx in [('all',np.ones(len(ids),bool))]+[(d,day==d) for d in np.unique(day)]:
                known=idx&(y<n)&(y!=i)
                hidden=idx&(y==i)
                fixed=idx&(y>=26)
                results={tag:np.array([auc(v,known,hidden),auc(v,known,fixed),
                                       auc(v,hidden,fixed)]) for tag,v in vector.items()}
                for tag,(a,b,c) in results.items():
                    da,db=np.array([a,b])-results['mask'][:2]
                    out.writerow([n,label,i,tag,known.sum(),hidden.sum(),fixed.sum(),
                                  a,b,a-b,c,da,db,da-db])


if __name__=='__main__':
    main(sys.argv[1])

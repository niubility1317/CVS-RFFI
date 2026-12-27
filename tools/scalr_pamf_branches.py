"""P01 K5 WiSig support folds. Report seven PAMF blocks and fixed ablations without query access.

Run with python -m tools.scalr_pamf_branches <local_artifacts> <destination.csv>.
The last seven columns describe the adaptive arm, including when repeated on control rows.
"""
import argparse
import csv
from pathlib import Path

from tools.scalr_label_permutation import load_support
from experiments.pamf_phase2_practical.milkr import scalr_exchange as ex
import numpy as np
m=ex.band
NATIVE=('sig1','sig2','sig3','fused','time','spectrum','pa')

def pamf(f):
    views=m.loc.coordinates(f)
    paired=np.concatenate([views[:,:4],views[:,4:]],axis=2)/np.sqrt(2)
    blocks=m.loc.blocks(f)[:,[2,3,5],:128]
    return np.concatenate([paired,blocks],axis=1)

def center_off(K):
    """U-center with zero diagonal so self-pairs do not dominate K=4 training."""
    n=K.shape[-1]
    z=K.copy()
    i=np.arange(n)
    z[...,i,i]=0.
    sums=z.sum(-1,keepdims=True)
    z-=(sums+sums.swapaxes(-2,-1))/(n-2)-sums.sum(-2,keepdims=True)/((n-1)*(n-2))
    z[...,i,i]=0.
    return z.reshape(-1,n*n)

def reliability(G,y):
    """Redundancy-penalized alignment, clipped and shrunk halfway to uniform."""
    v=center_off(G)
    v/=np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-12)
    t=center_off((y[:,None]==y[None]).astype(float))
    alpha=(v@t.T).ravel()/np.linalg.norm(t)
    w=np.linalg.solve(v@v.T+np.eye(len(v)),alpha).clip(min=0)
    total=w.sum()
    w=w/total if total>0 else np.full(len(w),1/len(w))
    return alpha,.5*w+.5/len(w)

def native_grams(fa,fb):
    left,right=pamf(fa),pamf(fb)
    return m.loc.affinity(left,left),m.loc.affinity(right,left)

def mix(a,b,w):
    return np.tensordot(w,a,axes=1),np.tensordot(w,b,axes=1)

def candidates(a,b,fa,fb,y):
    g,h=m.gram(a,a),m.gram(b,a)
    op=[ex.core.Adaptation.fit(a,y,g[0],mask,mode) for mask,mode in
        [(np.ones(len(y),bool),'joint'),(y<fa['teacher_probs'].shape[1],'old')]]
    phase=np.mean([ex.auxiliary(o,a,g[0],training=True) for o in op],0)
    raw=[ex.auxiliary(o,b,h[0]) for o in op]
    cross=np.mean([entry[0] for entry in raw],0)
    ga,gb=native_grams(fa,fb)
    alpha,w=reliability(ga,y)
    pamf_a,pamf_b=mix(ga,gb,w)
    p0=phase+g.mean(0)+m.wave.kernels(a,a).mean(0)
    p1=cross+h.mean(0)+m.wave.kernels(b,a).mean(0)
    g0=m.loc.affinity(m.loc.blocks(fa),m.loc.blocks(fa)).mean(0)
    g1=m.loc.affinity(m.loc.blocks(fb),m.loc.blocks(fa)).mean(0)
    yield 'r74',(p0+g0)/4,(p1+g1)/4,w
    yield 'without_pamf',p0/3,p1/3,w
    yield 'pamf_only',pamf_a,pamf_b,w
    yield 'equal',(p0+ga.mean(0))/4,(p1+gb.mean(0))/4,w
    yield 'adaptive',(p0+pamf_a)/4,(p1+pamf_b)/4,w
    yield 'balanced',(p0/3+pamf_a)/2,(p1/3+pamf_b)/2,w
    yield 'interaction',(p0+phase*pamf_a)/4,(p1+cross*pamf_b)/4,w
    yield 'residual',(p0+pamf_a+phase*pamf_a)/5,(p1+pamf_b+cross*pamf_b)/5,w
    for j,key in enumerate(NATIVE):
        yield key,ga[j],gb[j],w
        keep=np.arange(len(w))!=j
        yield 'omit_'+key,(p0+ga[keep].mean(0))/4,(p1+gb[keep].mean(0))/4,w

def run_branch(a,b,fa,fb,y):
    names=[]
    data=[]
    for name,g,q,w in candidates(a,b,fa,fb,y):
        obj=ex.Geometry.fit(g,y,embedding_weight=2.)
        d=obj.distances(q)
        names.append(name)
        data.extend([d[1],d[-1]])
    return names,np.stack(data),w



def trials(root,rx):
    data,ids,_=load_support(root,rx)
    iq=data.pop('observed_iq')
    x=iq[:,0]+1j*iq[:,1]
    # The final geometry is a set function. Evaluate all 26 once, not once per order.
    new=np.arange(6,26)
    schedules=(new,new.reshape(5,4).T.ravel(),np.random.default_rng(3811).permutation(new))
    tasks=[(0,0,new)]
    for order,seq in enumerate(schedules):
        tasks.extend((order,j+1,b) for j,b in enumerate(seq.reshape(4,5)))
    for order,block,devices in tasks:
        cols=np.r_[np.arange(6),devices]
        n=len(cols)
        use=(cols[:,None]*5+np.arange(5)).ravel()
        target=np.repeat(np.arange(n),5)
        weights=[]
        results={}
        for train,test in m.wave.physical_folds(target,ids[use]):
            a,b=use[train],use[test]
            assert not set(ids[a])&set(ids[b])
            def subset(i):
                return {k:v[i] for k,v in data.items()}
            names,d,w=run_branch(x[a],x[b],subset(a),subset(b),target[train])
            weights.append(w)
            for name,dist in zip(names,d[1::2],strict=True):
                q=results.setdefault(name,np.full((5*n,n),np.nan))
                assert np.isnan(q[test]).all()
                q[test]=dist
        for name,q in results.items():
            assert np.isfinite(q).all()
            pred=q.argmin(1)
            p=q[np.arange(5*n),target]
            q[np.arange(5*n),target]=np.inf
            rival=q.min(1)
            margin=(rival-p)/(rival+p)
            yield dict(rx=rx,order=order,block=block,classes=n,arm=name,
                       correct=int((pred==target).sum()),count=len(target),
                       old_correct=int((pred[:30]==target[:30]).sum()),
                       new_correct=int((pred[30:]==target[30:]).sum()),
                       relative_gap=margin.mean(),q10=np.quantile(margin,.10),
                       **{'w_'+key:v for key,v in zip(NATIVE,np.mean(weights,axis=0),strict=True)})


if __name__=='__main__':
    ap=argparse.ArgumentParser(description=__doc__)
    ap.add_argument('root',type=Path)
    ap.add_argument('output',type=Path)
    args=ap.parse_args()
    rows=[row for rx in ('1-1','14-7') for row in trials(args.root,rx)]
    with args.output.open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,list(rows[0]),lineterminator='\n')
        writer.writeheader()
        writer.writerows(rows)

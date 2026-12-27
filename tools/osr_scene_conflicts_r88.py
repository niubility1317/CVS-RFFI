"""Post-score impossibility bounds using the global and scene-level P0 budgets simultaneously."""
import json
import sys
from pathlib import Path
import numpy as np
from scipy.optimize import linprog
from scipy.sparse import coo_matrix
from experiments.osr.score import P0_SUBSETS
from experiments.pamf_phase2_practical.io import read,require
from tools.osr_dominance import conflicts


def budgets(y,hit,known,scene,groups):
    """Represent each normalized P0 budget as exact numerator/denominator per packet."""
    numerators,denominators,labels=[],[],[]
    for g in groups:
        sel=np.ones(len(y),bool) if g=='all' else scene==g
        for tag,mask,times in [('FR',sel&known,10),('loss',sel&known,50),('FAR',sel&~known,10)]:
            tx,idx,counts=np.unique(y[mask],return_inverse=True,return_counts=True)
            require(len(tx)>0,'Absent device population')
            bottom=np.ones(len(y),dtype=np.int64)
            bottom[mask]=len(tx)*counts[idx]
            numerators.append(times*(mask&hit if tag=='loss' else mask))
            denominators.append(bottom)
            labels.append(g+'/'+tag)
    return np.stack(numerators).T,np.stack(denominators).T,labels


def bound(edges,num,den):
    """Only solve for nonnegative weights on conflicts and costs, never for decisions."""
    k,u=edges.shape
    left,right=np.nonzero(edges)
    m=len(left)
    if not m:
        return 0,1,np.zeros(num.shape[1],dtype=np.int64)
    # At each endpoint incident mass is bounded by the weighted normalized budgets.
    row,col=np.nonzero(num)
    A=coo_matrix((np.r_[np.ones(2*m),-num[row,col]/den[row,col]],
                  (np.r_[left,right+k,row],np.r_[np.arange(m),np.arange(m),m+col])),
                 shape=(k+u,m+num.shape[1])).tocsr()
    c=np.r_[-np.ones(m),np.zeros(num.shape[1])]
    result=linprog(c,A_ub=A,b_ub=np.zeros(k+u),A_eq=(c+1)[None],b_eq=[1.],
                   bounds=(0,None),method='highs-ipm')
    require(result.success,result.message)
    # Round the certificate and trim excess incident flow. All final checks use integers.
    scale=10**8
    mass=np.maximum(0,np.floor(result.x[:m]*scale)).astype(np.int64)
    prices=np.maximum(0,np.ceil(result.x[m:]*scale)).astype(np.int64)
    capacity=(num*prices[None,:]//den).sum(1)
    for ends in (left,right+k):
        used=np.zeros(k+u,dtype=np.int64)
        np.add.at(used,ends,mass)
        for node in np.flatnonzero(used>capacity):
            excess=used[node]-capacity[node]
            for pos in np.flatnonzero(ends==node):
                delta=min(excess,mass[pos])
                mass[pos]-=delta
                excess-=delta
                if excess==0:
                    break
    paid=np.zeros(k+u,dtype=np.int64)
    np.add.at(paid,left,mass)
    np.add.at(paid,right+k,mass)
    require(prices.sum()>0 and (mass>=0).all() and (paid<=capacity).all(),'Invalid integer certificate')
    return int(mass.sum()),int(prices.sum()),prices


def component_bounds(cfg,folder,n,aligned,y,scene,pred,order,mask,count):
    """Can retaining the named pre-fusion values remove compulsory conflicts?"""
    from experiments.osr.named_hull import observations
    require(cfg['predictive_model']=='named_hull','Need the paired six-view hull experiment')
    with np.load(folder/'osr'/f'pred-{n}.npz') as f:
        aligned(f)
        pair,hull=observations(f['predictive'])
    rows=np.arange(len(y))
    a=pair[rows,pred]
    b=hull[rows,pred]
    # High candidate support and low support for the same competitor both favor acceptance.
    extra=np.column_stack((a[:,:6],-a[:,6:],b[:,:,0],-b[:,:,1]))
    k=y<n
    hit=pred[k]==y[k]
    num,den,labels=budgets(y[order],pred[order]==y[order],k[order],scene[order],P0_SUBSETS)
    out=[]
    for scope,width in [('margins',0),('candidate',6),('candidate_rival',12),('with_hull',16)]:
        edges=mask&conflicts(extra[k,:width],extra[~k,:width])
        value,total,prices=bound(edges,num,den)
        out.append(dict(n=n,scope=scope,budgets='overall_and_scenes',columns=count+width,
                        edges=int(edges.sum()),hit_edges=int(edges[hit].sum()),miss_edges=int(edges[~hit].sum()),
                        mass=value,price=total,ratio=value/total,excluded=value*10**9>total*(10**9+1),
                        active=' '.join(f'{name}={w}' for name,w in zip(labels,prices) if w)))
    return out


def evaluate(cfg,*,components=False):
    runs=Path.cwd().parents[1]/'runs'
    root=runs/cfg['run_id']
    require(read(root/'summary/status.json')['complete'],'Only after independent scoring')
    truth=read(runs/cfg['reference_run']/'private/truth.json')
    ids=np.array([r['id'] for r in truth['queries']])
    y=np.array([r['y'] for r in truth['queries']])
    scene=np.array([r['scene'] for r in truth['queries']])
    prefix,suffix=cfg['run_id'].rsplit('-r',1)
    folders=[runs/(prefix+'-r'+str(i)) for i in (67,*range(70,int(suffix)+1))]
    for i,folder in enumerate(folders):
        status=read(folder/'summary/status.json')
        require(status['complete'] and (i==0 or status['classifier_ref']==cfg['classifier_ref']),
                'Incomplete or different R88 run')
    out=[]
    for n,sid in zip(cfg['stages'],cfg['splits'],strict=True):
        def aligned(f):
            require(str(f['split'])==sid and np.array_equal(f['ids'],ids)
                    and f['names'].tolist()==truth['roster'][:n],'Unaligned predictions')
        with np.load(runs/cfg['classifier_ref']/'practical'/f'pred-{n}.npz') as head:
            aligned(head)
            require(str(head['arm'])=='neighbor','Expected R88')
            pred=head['y']
        columns=[]
        for f in folders:
            with np.load(f/'osr'/f'pred-{n}.npz') as a:
                aligned(a)
                columns.append(a['score'])
        z=np.column_stack(columns)
        require(np.isfinite(z).all(),'Nonfinite scores')
        k=y<n
        order=np.r_[np.flatnonzero(k),np.flatnonzero(~k)]
        mask=conflicts(z[k],z[~k])&(pred[k,None]==pred[None,~k])
        if components:
            out.extend(component_bounds(cfg,root,n,aligned,y,scene,pred,order,mask,z.shape[1]))
            continue
        for scope,edges in [('same_nominee',mask),('same_nominee_and_scene',mask&(scene[k,None]==scene[None,~k]))]:
            for subset,groups in [('overall',['all']),('overall_and_scenes',P0_SUBSETS)]:
                num,den,labels=budgets(y[order],pred[order]==y[order],k[order],scene[order],groups)
                value,total,prices=bound(edges,num,den)
                out.append(dict(n=n,scope=scope,budgets=subset,columns=z.shape[1],edges=int(edges.sum()),
                    mass=value,price=total,ratio=value/total,excluded=value*10**9>total*(10**9+1),
                    active=' '.join(f'{name}={w}' for name,w in zip(labels,prices) if w)))
    return out


if __name__=='__main__':
    require(sys.argv[2:] in ([],['--components']),'Unexpected arguments')
    print(json.dumps(evaluate(read(sys.argv[1]),components=len(sys.argv)>2),allow_nan=False))

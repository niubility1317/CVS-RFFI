"""Nested support interventions and graph-regularized values for SCALR decisions."""
from dataclasses import dataclass
import numpy as np
from scipy.linalg import solve

from . import scalr_persistence as prev
from . import scalr_gain as g
from . import scalr_decoupled as d
from .scalr_oneshot import extract

OLD = g.OLD
CONTROLS = ('URP','guard','stage_veto','r11','both_rank','r12','parallel','joint')
ARMS = CONTROLS+('r13','graph_rank','identity_rank','rank_safe','switch_value','switch_safe',
                 'graph_parallel','prior_only','no_graph','no_risk','full','open_value')


def arms(k,n):
    if k!=5:
        raise ValueError('Five physical shots required')
    return ARMS if n else ('B_R',)


def folds(y,ids):
    """Outer leave-one-shot-out with a fixed, physical-ID order per class."""
    ids = np.asarray(ids)
    if len(np.unique(ids))!=len(y) or not np.all(np.bincount(y)==5):
        raise ValueError('Five unique records per identity required')
    by_class = np.stack([i[np.argsort(ids[i])] for c in range(int(y.max())+1)
                         for i in [np.flatnonzero(y==c)]])
    for held in by_class.T:
        yield np.setdiff1d(np.arange(len(y)),held),held


def _actions(core,l,h,gaps,loc,prob):
    # A is the original group winner, B the runner-up. For the cross-group
    # action compare the original old winner to the R12-ranked new winner.
    result = {}
    for j,(z,offset) in enumerate(((l,0),(h,OLD))):
        a,b = g._top(z).T+offset
        rule = core.ranks[j]
        margin = (1-rule.weight)*d._margin(z)/rule.s+rule.weight*loc[:,j]/rule.p
        result[j] = (a,b,-np.tanh(.5*margin))
    new = np.where(result[1][2]>0,result[1][1],result[1][0])
    result[2] = (result[0][0],new,prob[:,1]-prob[:,0])
    return result


def outer_actions(y,ids,features,fixed):
    """Refit the whole B/C/rank/three-outcome stack without each outer record."""
    k = len(y)
    bank = {i:(np.empty(k,int),np.empty(k,int),np.empty(k)) for i in range(3)}
    gap,fold = np.empty(k),np.empty(k,int)
    def take(rows):
        return {key:value[rows] for key,value in features.items()}
    for index,(train,held) in enumerate(folds(y,ids)):
        old,new = train[y[train]<OLD],train[y[train]>=OLD]
        anchor = g.ridge.fit_B(take(old),y[old],ids[old],fixed=fixed)
        joint = g.adapt(anchor.append(take(new),y[new],ids[new]),anchor)
        if not np.array_equal(np.asarray(joint.ids),ids[train]):
            raise ValueError('Outer support order changed')
        core,_ = g.register(joint,take(train),anchor,fixed)
        q = take(held)
        b = anchor.evaluate(q)[0][0]
        l,h,gaps,z,loc,_,w,_ = prev._inputs(core,q,b)
        flip = core.ranks[1].choose(h,loc[:,1])
        p = core.models[2].probabilities(g.design(l,h,gaps,z,loc,w,flip))
        actions = _actions(core,l,h,gaps,loc,p)
        for arm in bank:
            for target,value in zip(bank[arm],actions[arm],strict=True):
                target[held] = value
        gap[held],fold[held] = gaps['stage_veto'],index
    return bank,gap,fold


def diffusion(bank,y,keep):
    """True identity to closest within-group rival; edges never use query rows."""
    count = int(y.max())+1
    graph = np.zeros((count,count))
    for j,mask in enumerate((y<OLD,y>=OLD)):
        i = keep & mask
        a,b,v = bank[j]
        rival = np.where(a==y,b,a)
        np.add.at(graph,(y[i],rival[i]),1.-np.abs(v[i]))
    graph += graph.T
    degree = np.sqrt(graph.sum(1))
    denom = degree[:,None]*degree[None,:]
    adj = np.divide(graph,denom,out=np.zeros_like(graph),where=denom>0)
    kernel = solve(2*np.eye(count)-adj,np.eye(count),assume_a='pos')
    diag = np.sqrt(kernel.diagonal())
    return kernel/(diag[:,None]*diag[None,:]),int(np.count_nonzero(graph)//2)


def _kernel(M,a,b,c,d,cross):
    ac = M[np.ix_(a,c)]
    bd = M[np.ix_(b,d)]
    if cross:
        return .5*ac*bd+.25*(ac+bd)
    ad = M[np.ix_(a,d)]
    bc = M[np.ix_(b,c)]
    # Antisymmetric tensor and difference kernels: reversing a pair negates value.
    return .5*(ac*bd-ad*bc)+.25*(ac+bd-ad-bc)


def corrections(bank,gap,y,keep,M,k):
    count = len(M)
    values = np.zeros((3,count,count))
    old = y<OLD
    for j,region in enumerate((old,~old,np.ones_like(old))):
        sel = keep & region
        a,b,v = (col[sel] for col in bank[j])
        target = (b==y[sel]).astype(float)-(a==y[sel]).astype(float)
        cross = j==2
        if cross:
            # Equal total mass for the two real groups. Smooth emphasis near
            # the group boundary without discarding the two-wrong outcomes.
            weight = 1./(1.+np.abs(gap[sel]))
            for mask in (old[sel],~old[sel]):
                weight[mask] *= (.5*len(a))/weight[mask].sum()
        else:
            weight = np.ones(len(a))
        gram = _kernel(M,a,b,a,b,cross)
        alpha = solve(gram+np.diag(k/weight),target-v,assume_a='pos')
        ii,jj = np.indices((count,count)).reshape(2,-1)
        use = ((ii<OLD)&(jj>=OLD) if cross else
               ((ii<OLD)==(j==0))&((jj<OLD)==(j==0))&(ii!=jj))
        values[j,ii[use],jj[use]] = _kernel(M,ii[use],jj[use],a,b,cross)@alpha
    return values


def learn(bank,gap,y,fold,k):
    keep = np.ones(len(y),bool)
    M,edges = diffusion(bank,y,keep)
    graph = corrections(bank,gap,y,keep,M,k)
    identity = corrections(bank,gap,y,keep,np.eye(len(M)),k)
    deleted = []
    for j in range(k):
        subset = fold!=j
        kernel,_ = diffusion(bank,y,subset)
        deleted.append(corrections(bank,gap,y,subset,kernel,k))
    uncertainty = np.sqrt((k-1)*np.var(deleted,axis=0))
    diagnostics = dict(edges=edges,outer_rows=len(y))
    for j,mask in enumerate((y<OLD,y>=OLD,keep)):
        a,b,v = (t[mask] for t in bank[j])
        for label,value in [('win',(b==y[mask]).sum()),('loss',(a==y[mask]).sum()),
                            ('neither',((b!=y[mask])&(a!=y[mask])).sum())]:
            diagnostics[f'action{j}_{label}'] = int(value)
        diagnostics[f'action{j}_spread'] = float(uncertainty[j,a,b].mean())
        diagnostics[f'action{j}_adjustment'] = float(np.abs(graph[j,a,b]).mean())
    return graph,identity,uncertainty,diagnostics


def policy(l,h,gaps,prob,actions,graph,identity,uncertainty):
    base,proposal = gaps['stage_veto'],gaps['r11']
    eligible = (base>=0)&(proposal<0)
    credible = g._credible(prob)
    transfer = g._swap(h,actions[1][2]>0)
    def scores(adjust,penalty):
        return [prior+adjust[j,a,b]-penalty[j,a,b] for j,(a,b,prior) in actions.items()]
    zero = np.zeros_like(graph)
    origin = [actions[j][2] for j in range(3)]
    learned = scores(graph,zero)
    local = scores(identity,zero)
    safe = scores(graph,uncertainty)
    def choose(vals,mode):
        vo,vn,vx = vals
        if mode=='rank':
            switch = np.zeros(len(l),bool)
        elif mode=='parallel':
            switch = eligible&credible
        else:
            switch = eligible&(vx>np.maximum(vo,0.))
            if mode!='open':
                switch &= credible
        left = g._swap(l,vo>0)
        right = g._swap(h,vn>0)
        right = np.where(switch[:,None],transfer,right)
        return d._compose(left,right,np.where(switch,proposal,base))
    return dict(graph_rank=choose(learned,'rank'),identity_rank=choose(local,'rank'),
                rank_safe=choose(safe,'rank'),graph_parallel=choose(learned,'parallel'),
                switch_value=choose([*origin[:2],learned[2]],'compare'),
                switch_safe=choose([*origin[:2],safe[2]],'compare'),
                prior_only=choose(origin,'compare'),no_graph=choose(local,'compare'),
                no_risk=choose(learned,'compare'),full=choose(safe,'compare'),
                open_value=choose(safe,'open'))


@dataclass(frozen=True)
class State:
    parent: object
    audit: dict
    params: tuple = ()

    @property
    def source(self):
        return self.parent.source

    def evaluate(self,features,x,p):
        if not self.params:
            return self.parent.evaluate(features,x,p)
        controls,raw = self.parent.decisions(features)
        l,h,gaps,loc,prob = raw
        actions = _actions(self.parent.core,*raw)
        result = {k:controls[k] for k in CONTROLS}
        result['r13'] = controls['full']
        result.update(policy(l,h,gaps,prob,actions,*self.params))
        return result


def fit(features,x,p,y,ids,fixed,previous=None,anchor=None):
    if previous is None:
        parent = prev.fit(features,x,p,y,ids,fixed)
        return State(parent,parent.audit)
    parent = prev.fit(features,x,p,y,ids,fixed,previous.parent,anchor.parent)
    source = parent.source
    bank,gap,fold = outer_actions(source.y,np.asarray(source.ids),parent.core.features,fixed)
    graph,identity,spread,diag = learn(bank,gap,source.y,fold,source.k)
    return State(parent,dict(parent.audit,actions=diag),(graph,identity,spread))

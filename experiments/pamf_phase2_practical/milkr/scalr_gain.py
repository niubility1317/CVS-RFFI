"""SCALR R12: local pair adjudication and a three-outcome switch policy."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize, brentq
from scipy.special import expit, logsumexp, softmax

from . import scalr_counter as r11
from . import scalr_decoupled as r10
from . import scalr_incremental as ridge
from .scalr_centroid import metric
from .scalr_constrained import adapt
from .scalr_oneshot import extract

OLD = ridge.OLD
ARMS = ('URP','guard','stage_veto','r11','vote','pair_veto','margin_gain','expect',
        'credible','hard_rank','new_rank','old_rank','both_rank','rank_gate','switch_rank','full')


def arms(k,n):
    if k!=5:
        raise ValueError('Pair pilot requires five physical rows per class')
    return ARMS if n else ('B_R',)


@dataclass(frozen=True)
class Pairs:
    indices: np.ndarray
    slope: np.ndarray
    bias: np.ndarray
    gram: np.ndarray
    class_rows: np.ndarray

    def margin(self,cross,a,b):
        take = self.indices[a,b]
        values = np.take_along_axis(cross,take,axis=1)
        return (values*self.slope[a,b]).sum(1)+self.bias[a,b]


def pairs(G,y):
    """Dual Fisher direction for each class pair. Its two training means score +1/-1."""
    count = int(y.max())+1
    rows = np.stack([np.flatnonzero(y==c) for c in range(count)])
    k = rows.shape[1]
    if k<2:
        raise ValueError('Pair geometry needs at least two rows per class')
    a,b = np.triu_indices(count,1)
    ids = np.column_stack((rows[a],rows[b]))
    block = G[ids[:,:,None],ids[:,None,:]]
    I = np.eye(2*k)
    H = I-np.kron(np.eye(2),np.ones((k,k))/k)
    between = np.repeat([1.,-1.],k)/k
    scatter = H@block@H
    reg = np.trace(scatter,axis1=1,axis2=2)/(2*k-2)
    if np.any(reg<=0):
        raise ValueError('No within-pair variance')
    # Keep the vector RHS two-dimensional per block on NumPy 1.x and 2.x.
    correction = np.linalg.solve(scatter+reg[:,None,None]*I,(H@block@between)[...,None])
    direction = between-(H@correction)[...,0]
    proj = (block@direction[...,None])[...,0]
    span = proj@between
    if np.any(span<=0) or not np.isfinite(span).all():
        raise ValueError('Unresolved pair separation')
    weights = 2*direction/span[:,None]
    offset = -2*proj.mean(1)/span
    index = np.zeros((count,count,2*k),dtype=int)
    alpha = np.zeros_like(index,dtype=float)
    bias = np.zeros((count,count))
    index[a,b] = index[b,a] = ids
    alpha[a,b],alpha[b,a] = weights,-weights
    bias[a,b],bias[b,a] = offset,-offset
    return Pairs(index,alpha,bias,G,rows)


def _pairs(source):
    e = source.experts[0]
    return pairs(e.factor@e.factor.T-e.spec[2]*np.eye(len(source.y)),source.y)


def _cross(source,features):
    e = source.experts[0]
    return ridge._pair(ridge._views(features,[e.spec]),source.views,e.spec,e.tau)[0]


def _top(z):
    return np.argsort(-z,axis=1,kind='stable')[:,:2]


def _geometry(model,cross,left,right):
    a,b = _top(left).T
    c,d = (_top(right)+OLD).T
    return np.column_stack([model.margin(cross,x,y) for x,y in ((a,b),(c,d),(a,c),(a,d))])


def _decision_scores(rule,scale,steps,r,w,b,dist):
    left,right,u,v,raw,z = r11.signals(rule,r,w,b,dist)
    directions = r11._directions(v,raw,z,scale)
    def gap(name):
        return u+sum(coef*directions[k] for k,coef in steps[name].items())
    gaps = dict(URP=u,guard=gap('guard'),stage_veto=gap('stage_veto'),r11=gap('full'))
    return left,right,gaps,z/scale


@dataclass(frozen=True)
class Rank:
    s: float
    p: float
    weight: float

    def choose(self,z,evidence):
        d = (1.-self.weight)*r10._margin(z)/self.s+self.weight*evidence/self.p
        return d<0


def rank_fit(z,local,y,k):
    a,b = _top(z).T
    keep = (a==y)|(b==y)
    m = r10._margin(z)
    s,p = r10._scale(m),r10._scale(local)
    root = m[keep]/s
    delta = local[keep]/p-root
    target = (a[keep]==y[keep]).astype(float)
    def grad(t):
        return float(delta@(expit(root+t*delta)-target)/len(y)+t/k)
    weight = 0. if grad(0.)>=0 else 1. if grad(1.)<=0 else brentq(grad,0.,1.)
    return Rank(s,p,float(weight))


def _swap(z,mask):
    out = z.copy()
    a,b = _top(z).T
    rows = np.flatnonzero(mask)
    out[rows,a[rows]],out[rows,b[rows]] = z[rows,b[rows]],z[rows,a[rows]]
    return out


def design(left,right,gaps,z,local,w,flip):
    """Geometry and reliability of the actual proposed candidate, in either order."""
    a = left.argmax(1)
    c,d = _top(right).T
    winner = np.where(flip,d,c)
    old_ok = (a==w[:,:OLD].argmax(1))
    new_ok = (winner==w[:,OLD:].argmax(1))
    sign = np.where(flip,-1.,1.)
    return np.column_stack((gaps['stage_veto'],r10._margin(left),sign*r10._margin(right),
                            z,old_ok,new_ok,local[:,0],sign*local[:,1],
                            np.where(flip,local[:,3],local[:,2])))


@dataclass(frozen=True)
class Outcomes:
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    def probabilities(self,x):
        a = (x-self.center)/self.scale
        return softmax(a@self.weights[:-1]+self.weights[-1],axis=1)


def outcomes(x,y,left,right,k):
    # The null outcome contributes to the likelihood, including when the
    # true group was predictable but neither proposed identity was correct.
    old = y<OLD
    code = np.where(left.argmax(1)==y,0,np.where(right.argmax(1)+OLD==y,1,2))
    mass = np.where(old,.5/old.sum(),.5/(~old).sum())
    center = mass@x
    scale = np.sqrt(mass@((x-center)**2))
    scale[scale<1e-10] = 1.
    X = np.column_stack(((x-center)/scale,np.ones(len(y))))
    target = np.eye(3)[code]
    def objective(flat):
        w = flat.reshape(-1,3)
        score = X@w
        risk = mass@(logsumexp(score,axis=1)-(target*score).sum(1))
        grad = X.T@(mass[:,None]*(softmax(score,axis=1)-target))
        return risk+.5*(flat@flat)/k,grad.ravel()+flat/k
    opt = minimize(objective,np.zeros(X.shape[1]*3),jac=True,method='L-BFGS-B')
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('Outcome calibration: '+opt.message)
    return Outcomes(center,scale,opt.x.reshape(-1,3)),np.bincount(code,minlength=3).tolist()


def _held(source,features,fixed):
    y,ids = source.y,np.asarray(source.ids)
    r = np.empty((len(y),source.count))
    w,raw,local = (np.empty_like(r) for _ in range(3))
    b = np.empty((len(y),OLD))
    blocks = []
    def take(rows):
        return {k:v[rows] for k,v in features.items()}
    for train,held in ridge.folds(y,source.ids):
        i,j = train[y[train]<OLD],train[y[train]>=OLD]
        anchor = ridge.fit_B(take(i),y[i],ids[i],fixed=fixed)
        joint = adapt(anchor.append(take(j),y[j],ids[j]),anchor)
        q = take(held)
        bank = metric(joint)[0].evaluate(q)
        r[held],w[held] = bank['reference'],bank['whiten']
        b[held] = anchor.evaluate(q)[0][0]
        raw[held],local[held] = r11.neighborhood(joint).evaluate(joint,q)
        blocks.append((held,_pairs(joint),_cross(joint,q)))
    return r,w,b,(raw,local),blocks


def _credible(prob):
    return (prob[:,1]>prob[:,0])&(prob[:,1]>prob[:,2])


@dataclass(frozen=True)
class State:
    source: object
    features: dict
    head: object
    audit: dict
    anchor: object = None
    rule: object = None
    scale: float = 0.
    steps: object = None
    neighbors: object = None
    geometry: object = None
    ranks: tuple = ()
    models: tuple = ()

    def evaluate(self,features,x,p):
        bank = self.head.evaluate(features)
        if self.anchor is None:
            return dict(B_R=bank['reference'])
        r,w = bank['reference'],bank['whiten']
        b = self.anchor.evaluate(features)[0][0]
        dist = self.neighbors.evaluate(self.source,features)
        l,h,gaps,z = _decision_scores(self.rule,self.scale,self.steps,r,w,b,dist)
        loc = _geometry(self.geometry,_cross(self.source,features),l,h)
        fl,fh = (rank.choose(scores,loc[:,i]) for i,(rank,scores) in enumerate(zip(self.ranks,(l,h))))
        l2,h2 = _swap(l,fl),_swap(h,fh)
        x0 = design(l,h,gaps,z,loc,w,np.zeros_like(fh))
        x1 = design(l,h,gaps,z,loc,w,fh)
        margin = self.models[0].probabilities(x0[:,:3])
        plain = self.models[1].probabilities(x0)
        ranked = self.models[2].probabilities(x1)
        base,proposal = gaps['stage_veto'],gaps['r11']
        # Declining a proposed switch restores the exact stage-veto decision.
        def allow(mask):
            return np.where(mask,proposal,base)
        take = (base>=0)&(proposal<0)
        selected = np.where(take[:,None],h2,h)
        compose = r10._compose
        outputs = {k:compose(l,h,g) for k,g in gaps.items()}
        outputs.update(vote=compose(l,h,allow(x0[:,5]>0)),
                       pair_veto=compose(l,h,allow((loc[:,1]>0)&(loc[:,2]<0))),
                       margin_gain=compose(l,h,allow(_credible(margin))),
                       expect=compose(l,h,allow(plain[:,1]>plain[:,0])),
                       credible=compose(l,h,allow(_credible(plain))),
                       hard_rank=compose(l,_swap(h,loc[:,1]<0),base),
                       new_rank=compose(l,h2,base),old_rank=compose(l2,h,base),
                       both_rank=compose(l2,h2,base),
                       rank_gate=compose(l,h2,allow(_credible(ranked))),
                       switch_rank=compose(l,selected,proposal),
                       full=compose(l,selected,allow(_credible(ranked))))
        return outputs


def fit(features,x,p,y,ids,fixed,previous=None,anchor=None):
    if not np.array_equal(features['teacher_probs'],p):
        raise ValueError('Mismatched old-head support')
    if previous is None:
        source = ridge.fit_B(features,y,ids,fixed=fixed)
        arms(source.k,0)
        return State(source,features,metric(source)[0],dict(query_fit=False))
    source = adapt(previous.source.append(features,y,ids),anchor.source)
    merged = {k:np.concatenate((previous.features[k],v)) for k,v in features.items()}
    return register(source,merged,anchor.source,fixed)[0]


def register(source,merged,anchor,fixed):
    """Expose support-only calibration rows to successor readouts without refitting."""
    y,k = source.y,source.k
    r,w,b,dist,blocks = _held(source,merged,fixed)
    rule,audit = r10.learn(r,w,b,y,k)
    scale,steps,diag = r11.learn(rule,r,w,b,dist,y,k)
    left,right,gaps,z = _decision_scores(rule,scale,steps,r,w,b,dist)
    loc = np.empty((len(y),4))
    for held,model,cross in blocks:
        loc[held] = _geometry(model,cross,left[held],right[held])
    old = y<OLD
    ranks = (rank_fit(left[old],loc[old,0],y[old],k),
             rank_fit(right[~old],loc[~old,1],y[~old]-OLD,k))
    flip = ranks[1].choose(right,loc[:,1])
    x0 = design(left,right,gaps,z,loc,w,np.zeros_like(flip))
    x1 = design(left,right,gaps,z,loc,w,flip)
    m0,_ = outcomes(x0[:,:3],y,left,right,k)
    m1,counts = outcomes(x0,y,left,right,k)
    m2,after = outcomes(x1,y,left,_swap(right,flip),k)
    audit.update(diag)
    audit['gain'] = dict(old_pair_weight=ranks[0].weight,new_pair_weight=ranks[1].weight,
                         held_flips=int(flip.sum()),old_correct=counts[0],new_correct=counts[1],
                         neither=counts[2],new_after=after[1],neither_after=after[2])
    state = State(source,merged,metric(source)[0],audit,anchor,rule,scale,steps,
                  r11.neighborhood(source),_pairs(source),ranks,(m0,m1,m2))
    return state,(left,right,gaps,loc,dist[1],w,blocks)

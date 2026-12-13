"""SCALR: independent old/new corrections using local support and stage recall."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit

from . import scalr_decoupled as prior
from . import scalr_incremental as ridge
from .scalr_centroid import metric
from .scalr_constrained import adapt
from .scalr_oneshot import extract

OLD = ridge.OLD
ARMS = ('URP','guard','raw_veto','veto','stage','stage_veto','counter','twin',
        'balanced','unlimited','full','all_rows','flat','plain_pair')


def arms(k,n):
    if k!=5:
        raise ValueError('The local evidence pilot needs five support rows per class')
    return ARMS if n else ('B_R',)


@dataclass(frozen=True)
class Neighborhood:
    index: np.ndarray
    radius: np.ndarray

    def evaluate(self,source,features):
        e = source.experts[0]
        views = ridge._views(features,[e.spec])
        _,_,distance = ridge._pair(views,source.views,e.spec,e.tau)
        def nearest_two(d):
            return np.partition(d[:,self.index],1,axis=2)[:,:,:2].mean(2)
        return nearest_two(distance),nearest_two(distance/self.radius)


def neighborhood(source):
    e = source.experts[0]
    _,_,d = ridge._pair(source.views,source.views,e.spec,e.tau)
    index = np.stack([np.flatnonzero(source.y==c) for c in range(source.count)])
    same = source.y[:,None]==source.y[None,:]
    np.fill_diagonal(same,False)
    # A support point cannot establish its own radius. Pool one observation
    # of common scatter with the other K-1 physical records of its identity.
    common = float(d[same].mean())
    if not np.isfinite(common) or common<=0:
        raise ValueError('No positive support scatter')
    radius = ((d*same).sum(1)+common)/source.k
    return Neighborhood(ridge._readonly(index),ridge._readonly(radius))


def _contrast(distance,old,new):
    rows = np.arange(len(distance))
    a = distance[rows,old.argmax(1)]
    b = distance[rows,OLD+new.argmax(1)]
    return np.log(np.maximum(b,1e-12)/np.maximum(a,1e-12))


def signals(rule,r,w,b,dist):
    old = r[:,:OLD]
    new = rule.new.mix(r[:,OLD:],w[:,OLD:])
    u = (prior._gap(r)+rule.utility.change(r))/rule.utility.scale
    v = prior._evidence(r,w,b,rule.scales)
    raw,local = (_contrast(d,old,new) for d in dist)
    return old,new,u,v,raw,local


def _strength(u,d,y,valid,allocation,k):
    """Convex one-dimensional change to winner utility, anchored at no change."""
    old = y<OLD
    mass = np.where(old,allocation/old.sum(),(1.-allocation)/(~old).sum())
    penalty = float(mass@(d*d))/k
    if not penalty:
        return 0.
    def derivative(t):
        return float((mass*valid*d)@(expit(u+t*d)-old)+t*penalty)
    if derivative(0.)>=0:
        return 0.
    return 1. if derivative(1.)<=0 else float(brentq(derivative,0.,1.))


def _directions(v,raw,z,scale):
    # The two signed columns have disjoint support. Ties abstain.
    evidence = np.tanh(z/scale)
    return dict(boost=v,raw=v*(raw>0),positive=v*(z>0),
                negative=np.minimum(evidence,0.),near=np.maximum(evidence,0.),
                up=np.ones_like(z),down=-np.ones_like(z))


def learn(rule,r,w,b,dist,y,k):
    left,right,u,v,raw,z = signals(rule,r,w,b,dist)
    old = y<OLD
    new = ~old
    valid = np.where(old,left.argmax(1),OLD+right.argmax(1))==y
    # Jeffreys smoothing for finite support. Use the derivative of the
    # harmonic mean evaluated at this registration's held utility recalls.
    a = (np.sum(old & valid & (u>0))+.5)/(old.sum()+1.)
    b_rec = (np.sum(new & valid & (u<0))+.5)/(new.sum()+1.)
    allocation = float(b_rec*b_rec/(a*a+b_rec*b_rec))
    scale = prior._scale(z)
    features = _directions(v,raw,z,scale)
    cap = {}
    for name,d in features.items():
        sign = -1 if name in ('negative','down') else 1
        subset = old if sign<0 else new
        cap[name] = prior.budget(sign*u[subset],sign*d[subset])[0]
    def solve(key,weight=allocation,mask=valid):
        return _strength(u,features[key],y,mask,weight,k)
    def fit_pair(pos,neg,weight=allocation,mask=valid,limit=True):
        return {key:min(solve(key,weight,mask),cap[key] if limit else 1.)
                for key in (pos,neg)}
    bounded = fit_pair('positive','negative')
    # Veto-only comparisons keep the R10 step. The adaptive version estimates
    # a fresh cap after the local veto has removed unsupported corrections.
    steps = dict(URP={},guard={'boost':rule.step},raw_veto={'raw':rule.step},
                 veto={'positive':rule.step},stage={'boost':min(solve('boost'),rule.step)},
                 stage_veto={'positive':bounded['positive']},
                 counter={'negative':bounded['negative']},
                 twin={'positive':cap['positive'],'negative':cap['negative']},
                 balanced=fit_pair('positive','negative',.5),
                 unlimited=fit_pair('positive','negative',limit=False),full=bounded,
                 all_rows=fit_pair('positive','negative',mask=np.ones(len(y),bool)),
                 flat=fit_pair('up','down'),plain_pair=fit_pair('near','negative'))
    audit = dict(local_scale=scale,allocation=allocation,held_old=float(a),held_new=float(b_rec),
                 local_old=float((z[old]>0).mean()),local_new=float((z[new]<0).mean()),
                 shared_vote_new=float(((z[new]>0)&(v[new]>0)).mean()),
                 cap=cap,steps=steps)
    return scale,steps,audit


def _held(features,source,fixed):
    y,ids = source.y,np.asarray(source.ids)
    r = np.empty((len(y),source.count))
    w = np.empty_like(r)
    b = np.empty((len(y),OLD))
    raw,local = np.empty_like(r),np.empty_like(r)
    def take(rows):
        return {k:v[rows] for k,v in features.items()}
    for train,held in ridge.folds(y,source.ids):
        left,right = train[y[train]<OLD],train[y[train]>=OLD]
        anchor = ridge.fit_B(take(left),y[left],ids[left],fixed=fixed)
        joint = adapt(anchor.append(take(right),y[right],ids[right]),anchor)
        held_x = take(held)
        z = metric(joint)[0].evaluate(held_x)
        r[held],w[held] = z['reference'],z['whiten']
        b[held] = anchor.evaluate(held_x)[0][0]
        raw[held],local[held] = neighborhood(joint).evaluate(joint,held_x)
    return r,w,b,(raw,local)


@dataclass(frozen=True)
class State:
    source: ridge.State
    features: dict
    head: object
    anchor: object
    rule: object
    neighbors: object
    scale: float
    steps: dict
    audit: dict

    def evaluate(self,features,x,p):
        bank = self.head.evaluate(features)
        if self.rule is None:
            return dict(B_R=bank['reference'])
        b = self.anchor.evaluate(features)[0][0]
        dist = self.neighbors.evaluate(self.source,features)
        old,new,u,v,raw,z = signals(self.rule,bank['reference'],bank['whiten'],b,dist)
        ds = _directions(v,raw,z,self.scale)
        return {key:prior._compose(old,new,u+sum(t*ds[j] for j,t in coeff.items()))
                for key,coeff in self.steps.items()}


def fit(features,x,p,y,ids,fixed,previous=None,anchor=None):
    if not np.array_equal(features['teacher_probs'],p):
        raise ValueError('Wrong old-head probability rows')
    if previous is None:
        source = ridge.fit_B(features,y,ids,fixed=fixed)
        arms(source.k,0)
        return State(source,features,metric(source)[0],None,None,None,0.,{},dict(query_fit=False))
    source = adapt(previous.source.append(features,y,ids),anchor.source)
    merged = {k:np.concatenate((previous.features[k],v)) for k,v in features.items()}
    r,w,b,dist = _held(merged,source,fixed)
    rule,audit = prior.learn(r,w,b,source.y,source.k)
    scale,steps,diag = learn(rule,r,w,b,dist,source.y,source.k)
    audit.update(diag)
    return State(source,merged,metric(source)[0],anchor.source,rule,neighborhood(source),
                 scale,steps,audit)

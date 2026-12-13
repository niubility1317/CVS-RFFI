"""Factorial rank/boundary pilot with a support-budgeted one-sided old-class rescue."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import brentq
from scipy.special import expit, softmax

from . import scalr_incremental as ridge
from .scalr_centroid import metric
from .scalr_complement import _risk
from .scalr_constrained import adapt
from .scalr_oneshot import extract

OLD = ridge.OLD
# Boundary, old rank, new rank. R = ridge, W = within-whitened centroid,
# U = conditional utility, P = held-contrast mixture, G = guarded utility.
FACTORS = {b+o+n: (b,o,n) for b in 'RWU' for o in 'RW' for n in 'RW'}
FACTORS.update(RRP=('R','R','P'), URP=('U','R','P'), UPP=('U','P','P'),
               uniform=('flat','R','P'), uncapped=('free','R','P'),
               GRR=('G','R','R'), GRW=('G','R','W'), full=('G','R','P'))


def arms(k,n):
    if k != 5:
        raise ValueError('The decoupled pilot needs five support rows per class')
    return tuple(FACTORS) if n else ('B_R','B_W')


def _gap(z):
    return z[:,:OLD].max(1) - z[:,OLD:].max(1)


def _center(z):
    return z - z.mean(1,keepdims=True)


def _scale(z):
    return max(float(np.sqrt(np.mean(z*z))), 1e-12)


def _margin(z):
    pair = np.partition(z, -2, axis=1)[:,-2:]
    return pair[:,1]-pair[:,0]


def _compose(old,new,gap):
    # The only group decision variable is gap. No ranker controls its own peak.
    return np.column_stack((old-old.max(1,keepdims=True)+gap[:,None],
                            new-new.max(1,keepdims=True)))


@dataclass(frozen=True)
class Rank:
    scales: tuple
    weight: float

    def mix(self,r,w):
        return (1-self.weight)*_center(r)/self.scales[0]+self.weight*_center(w)/self.scales[1]


def rank_fit(r,w,y,k):
    """Fit a single convex rank mixture on true-group held contrasts only."""
    r,w = _center(r),_center(w)
    sr,sw = _scale(r),_scale(w)
    root = r/sr
    delta = w/sw-root
    target = delta[np.arange(len(y)), y]
    def grad(t):
        p = softmax(root+t*delta,axis=1)
        return float(np.mean(np.sum(p*delta,axis=1)-target)+t/k)
    t = 0. if grad(0.) >= 0 else 1. if grad(1.) <= 0 else brentq(grad,0.,1.)
    return Rank((sr,sw),float(t))


def _evidence(r,w,b,scales):
    # Independent B anchor, current joint readout and white metric must agree
    # on the same old identity. A sharp new winner reduces the rescue.
    ro,wo = r[:,:OLD],w[:,:OLD]
    votes = (ro.argmax(1)==wo.argmax(1)) & (ro.argmax(1)==b.argmax(1))
    strength = np.minimum.reduce([_margin(z)/s for z,s in zip((ro,wo,b),scales[:3])])
    return votes * strength/(1.+_margin(w[:,OLD:])/scales[3])


def budget(gap,boost):
    """At most one new held group switch and one unit of soft mass, across new rows."""
    def spent(t):
        return float(np.sum(expit(gap+t*boost)-expit(gap)))
    hard = (gap<0)&(boost>0)
    crossings = np.sort(-gap[hard]/boost[hard])
    # Count exact ties conservatively, irrespective of the registered TX tie rule.
    hi = min(1.,float(crossings[1])*(1.-1e-10)) if len(crossings)>1 else 1.
    t = brentq(lambda a:spent(a)-1.,0.,hi) if spent(hi)>1. else hi
    flipped = int(np.sum((gap<0)&(gap+t*boost>=0)))
    return float(t),dict(step=float(t),soft=spent(t),crossings=flipped)


@dataclass(frozen=True)
class Rules:
    old: Rank
    new: Rank
    utility: object
    scales: tuple
    step: float
    flat: float

    def score(self,r,w,b):
        u = (_gap(r)+self.utility.change(r))/self.utility.scale
        boost = _evidence(r,w,b,self.scales)
        gaps = dict(R=_gap(r), W=_gap(w), U=u, G=u+self.step*boost,
                    free=u+boost, flat=u+self.flat)
        left = dict(R=r[:,:OLD],W=w[:,:OLD])
        right = dict(R=r[:,OLD:],W=w[:,OLD:])
        left['P'] = self.old.mix(left['R'],left['W'])
        right['P'] = self.new.mix(right['R'],right['W'])
        return {key:_compose(left[o],right[n],gaps[g]) for key,(g,o,n) in FACTORS.items()}


def learn(r,w,b,y,k):
    old = y<OLD
    new = ~old
    l = rank_fit(r[old,:OLD],w[old,:OLD],y[old],k)
    h = rank_fit(r[new,OLD:],w[new,OLD:],y[new]-OLD,k)
    risk = _risk(r,y,k,True)
    u = (_gap(r)+risk.change(r))/risk.scale
    scales = tuple(_scale(_margin(z)) for z in (r[:,:OLD],w[:,:OLD],b,w[:,OLD:]))
    boost = _evidence(r,w,b,scales)
    step,info = budget(u[new],boost[new])
    flat,control = budget(u[new],np.ones(new.sum()))
    audit = dict(old_weight=l.weight,new_weight=h.weight,utility=risk.weight.tolist(),
                 scales=scales,protected=info,uniform=control,
                 old_agreement=float(np.mean(boost[old]>0)),
                 new_agreement=float(np.mean(boost[new]>0)),query_fit=False)
    return Rules(l,h,risk,scales,step,flat),audit


def held_scores(features,source,fixed):
    y,ids = source.y,np.asarray(source.ids)
    r = np.empty((len(y),source.count))
    w = np.empty_like(r)
    b = np.empty((len(y),OLD))
    def take(rows):
        return {k:v[rows] for k,v in features.items()}
    for train,held in ridge.folds(y,source.ids):
        left,right = train[y[train]<OLD],train[y[train]>=OLD]
        anchor = ridge.fit_B(take(left),y[left],ids[left],fixed=fixed)
        joint = adapt(anchor.append(take(right),y[right],ids[right]),anchor)
        z = metric(joint)[0].evaluate(take(held))
        r[held],w[held] = z['reference'],z['whiten']
        b[held] = anchor.evaluate(take(held))[0][0]
    return r,w,b


@dataclass(frozen=True)
class State:
    source: ridge.State
    features: dict
    head: object
    anchor: object
    rules: object
    audit: dict

    def evaluate(self,features,x,p):
        raw = self.head.evaluate(features)
        r,w = raw['reference'],raw['whiten']
        if self.rules is None:
            return dict(B_R=r,B_W=w)
        b = self.anchor.evaluate(features)[0][0]
        return self.rules.score(r,w,b)


def fit(features,x,p,y,ids,fixed,previous=None,anchor=None):
    if not np.array_equal(features['teacher_probs'],p):
        raise ValueError('Wrong old-head probability rows')
    if previous is None:
        source = ridge.fit_B(features,y,ids,fixed=fixed)
        arms(source.k,0)
        return State(source,features,metric(source)[0],None,None,dict(query_fit=False))
    source = adapt(previous.source.append(features,y,ids),anchor.source)
    merged = {k:np.concatenate((previous.features[k],v)) for k,v in features.items()}
    rules,audit = learn(*held_scores(merged,source,fixed),source.y,source.k)
    return State(source,merged,metric(source)[0],anchor.source,rules,audit)

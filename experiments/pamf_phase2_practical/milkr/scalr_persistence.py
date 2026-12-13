"""Receiver uncertainty, hierarchical pair risk and one-step stability on SCALR."""
from dataclasses import dataclass

import numpy as np

from . import scalr_gain as gain
from . import scalr_decoupled as d
from . import scalr_counter as c
from .scalr_oneshot import extract

OLD = gain.OLD
FACTORS = ('joint','rx','pair','history','rx_pair','rx_history','pair_history','full')
ARMS = ('URP','guard','stage_veto','r11','both_rank','r12','rank_gate','parallel',
        *FACTORS,'direct_pair','fold_vote')


def arms(k,n):
    if k!=5:
        raise ValueError('The persistence pilot requires K=5')
    return ARMS if n else ('B_R',)


def _logits(model,x):
    return (x-model.center)/model.scale@model.weights[:-1]+model.weights[-1]


def _margins(logits):
    return logits[:,1,None]-logits[:,[0,2]]


def _pair_terms(left,right,y,prob,k):
    """One shrunk Newton step on the log tilt [-b, +b, 0] for each candidate pair."""
    a,b = left.argmax(1),right.argmax(1)
    new_count = right.shape[1]
    old = y<OLD
    code = (b+OLD==y).astype(float)-(a==y).astype(float)
    expected = prob[:,1]-prob[:,0]
    # Normalize effective counts across old and new without upweighting a record.
    mass = min(old.sum(),(~old).sum())/np.where(old,old.sum(),(~old).sum())
    resid = mass*(code-expected)
    info = mass*np.maximum(prob[:,0]+prob[:,1]-expected**2,0.)
    def stats(keys,size):
        s = np.bincount(keys,weights=resid,minlength=size)
        h = np.bincount(keys,weights=info,minlength=size)
        return s,h
    so,ho = stats(a,OLD)
    sn,hn = stats(b,new_count)
    sp,hp = stats(a*new_count+b,OLD*new_count)
    sp,hp = sp.reshape(OLD,new_count),hp.reshape(OLD,new_count)
    # Both marginal estimates exclude observations already in this cell.
    om = (so[:,None]-sp)/(k+ho[:,None]-hp)
    nm = (sn[None,:]-sp)/(k+hn[None,:]-hp)
    return sp/(k+hp),(sp+k*.5*(om+nm))/(k+hp)


@dataclass(frozen=True)
class Calibrator:
    global_model: object
    folds: tuple
    direct: np.ndarray
    pooled: np.ndarray

    def masks(self,x,left,right,stability):
        central = _margins(_logits(self.global_model,x))
        folds = np.stack([_margins(_logits(model,x)) for model in self.folds])
        # Delete-fold sensitivity at the final calibration layer only.
        uncertainty = np.sqrt((len(folds)-1)*folds.var(axis=0))
        key = left.argmax(1),right.argmax(1)
        pair = self.pooled[key][:,None]*np.array([2.,1.])
        history = np.column_stack((stability,np.zeros(len(x))))
        def positive(value):
            return (value>0).all(axis=1)
        result = {}
        for name in FACTORS:
            m = central.copy()
            if name=='full' or 'pair' in name:
                m += pair
            if name=='full' or 'rx' in name:
                m -= uncertainty
            if name=='full' or 'history' in name:
                m -= history
            result[name] = positive(m)
        result['direct_pair'] = positive(central+self.direct[key][:,None]*[2.,1.])
        result['fold_vote'] = (folds>0).all(axis=(0,2))
        return result


def _rerank(core,left,right,loc):
    a = core.ranks[0].choose(left,loc[:,0])
    b = core.ranks[1].choose(right,loc[:,1])
    return gain._swap(left,a),gain._swap(right,b),a,b


def _design(left,right,gaps,distance,loc,w,fl,fh,scale):
    # Recompute pair geometry, the two competitors and both white-head votes
    # for the actual post-rerank identities, not the unmodified R12 winners.
    z = c._contrast(distance,left,right)/scale
    values = gain.design(left,right,gaps,z,loc,w,np.zeros(len(left),bool))
    values[fl,1] *= -1.
    values[fh,2] *= -1.
    return values


def _fit_calibration(core,held):
    l,h,gaps,loc,distance,w,blocks = held
    left,right,fl,fh = _rerank(core,l,h,loc)
    geom = np.empty_like(loc)
    for subset,model,cross in blocks:
        geom[subset] = gain._geometry(model,cross,left[subset],right[subset])
    x = _design(left,right,gaps,distance,geom,w,fl,fh,core.scale)
    y,k = core.source.y,core.source.k
    model,counts = gain.outcomes(x,y,left,right,k)
    fold_models = []
    predictions = np.empty((len(y),3))
    for train,valid in gain.ridge.folds(y,core.source.ids):
        sub,_ = gain.outcomes(x[train],y[train],left[train],right[train],k)
        fold_models.append(sub)
        predictions[valid] = sub.probabilities(x[valid])
    direct,pooled = _pair_terms(left,right,y,predictions,k)
    votes = np.stack([_margins(_logits(sub,x)) for sub in fold_models])
    a,b = left.argmax(1),right.argmax(1)
    diag = dict(held_old_wins=counts[0],held_new_wins=counts[1],held_neither=counts[2],
                distinct_pairs=len(set(zip(a.tolist(),b.tolist()))),
                possible_pairs=int(pooled.size),mean_uncertainty=float(np.sqrt(2*votes.var(0)).mean()),
                direct_rms=d._scale(direct),pooled_rms=d._scale(pooled))
    return Calibrator(model,tuple(fold_models),direct,pooled),diag


def _inputs(core,features,b):
    bank = core.head.evaluate(features)
    r,w = bank['reference'],bank['whiten']
    dist = core.neighbors.evaluate(core.source,features)
    l,h,gaps,z = gain._decision_scores(core.rule,core.scale,core.steps,r,w,b,dist)
    cross = gain._cross(core.source,features)
    loc = gain._geometry(core.geometry,cross,l,h)
    return l,h,gaps,z,loc,dist[1],w,cross


def _history(previous,current,features,b):
    if previous.anchor is None:
        scores = b
        strength = d._margin(scores)/current.rule.scales[2]
    else:
        l,h,gaps,_,loc,_,_,_ = _inputs(previous,features,b)
        scores = _rerank(previous,l,h,loc)[0]
        strength = np.minimum(d._margin(scores)/previous.ranks[0].s,
                              np.maximum(0.,gaps['stage_veto']))
    return scores.argmax(1),np.tanh(strength)/np.sqrt(current.source.k)


@dataclass(frozen=True)
class State:
    core: object
    audit: dict
    previous: object = None
    calibration: object = None

    @property
    def source(self):
        return self.core.source

    def evaluate(self,features,x,p):
        if self.previous is None:
            return self.core.evaluate(features,x,p)
        return self.decisions(features)[0]

    def decisions(self,features):
        """Return C-stage controls and candidate evidence from one forward pass."""
        core = self.core
        b = core.anchor.evaluate(features)[0][0]
        l,h,gaps,z,loc,distance,w,cross = _inputs(core,features,b)
        left,right,fl,fh = _rerank(core,l,h,loc)
        orig = gain.design(l,h,gaps,z,loc,w,fh)
        prob = core.models[2].probabilities(orig)
        raw_mask = gain._credible(prob)
        geom = gain._geometry(core.geometry,cross,left,right)
        values = _design(left,right,gaps,distance,geom,w,fl,fh,core.scale)
        former,strength = _history(self.previous,core,features,b)
        masks = self.calibration.masks(values,left,right,strength*(former==left.argmax(1)))
        base,proposed = gaps['stage_veto'],gaps['r11']
        selected = np.where(((base>=0)&(proposed<0))[:,None],right,h)
        def gated(mask):
            return np.where(mask,proposed,base)
        out = {key:d._compose(l,h,v) for key,v in gaps.items()}
        out.update(both_rank=d._compose(left,right,base),
                   r12=d._compose(l,selected,gated(raw_mask)),
                   rank_gate=d._compose(l,right,gated(raw_mask)),
                   parallel=d._compose(left,right,gated(raw_mask)))
        out.update({key:d._compose(left,right,gated(mask)) for key,mask in masks.items()})
        return out,(l,h,gaps,loc,prob)


def fit(features,x,p,y,ids,fixed,previous=None,anchor=None):
    if previous is None:
        core = gain.fit(features,x,p,y,ids,fixed)
        return State(core,core.audit)
    if not np.array_equal(features['teacher_probs'],p):
        raise ValueError('Mismatched old-head support')
    source = gain.adapt(previous.source.append(features,y,ids),anchor.source)
    merged = {j:np.concatenate((previous.core.features[j],v)) for j,v in features.items()}
    core,held = gain.register(source,merged,anchor.source,fixed)
    calib,stats = _fit_calibration(core,held)
    return State(core,dict(core.audit,persistence=stats),previous.core,calib)

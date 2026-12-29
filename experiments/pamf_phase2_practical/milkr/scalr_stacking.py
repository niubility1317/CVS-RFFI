"""Support-only cross-fitting to reinstate early PAMF evidence in difficult decisions."""
from dataclasses import dataclass, replace

import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp, softmax

from . import scalr_cohort as fold, scalr_wave as wave, scalr_resample as votes
from . import scalr_pressure as pressure, scalr_renew as renew, scalr_paired_metric as domain
from .scalr_continuity import contest
from .scalr_pagr_fusion import Dual
from .scalr_pool_steer import Angular, add_evidence
from .scalr_subband import normalize
from .scalr_transfer import physical_folds
from .scalr_trust import Trust, combine


def early(view, y, ids, rule, stages, train, test):
    """Rebuild a proxy at one smaller shot count. Disable the proxy's second deletion."""
    history,states = [],[]
    bank = None
    start = 0
    for count in stages:
        choose = train[(y[train]>=start)&(y[train]<count)]
        features = fold.subset(view,choose)
        iq = features.pop('observed_iq')
        head = fold.inner_step(features,y[choose],ids[choose],rule,history,
                               shots=len(choose)//(count-start))
        head = replace(head,path='S0Q0',version='stack'+str(count))
        history.append(head)
        bank = wave.Wave.append(head,iq,bank)
        committee = votes.Committee.fit(head) if start else None
        neutral = pressure.Pressure(head.version,0.,0.,0,0,0) if start else None
        states.append(((bank,committee,neutral),renew.Bank.fit(head,bank)))
        start = count
    return renew.infer(history,states,fold.subset(view,test),only='neighbor',primary='neighbor')[0]['neighbor']


def proxy(bank,query,y,r,p,cut):
    n = int(y.max())+1
    valid = np.ones(len(y),bool)
    x,v,t,_ = domain.matrices(*bank,bank)
    op = domain.Domain.fit(bank[0],y,valid,x,v,t)
    x,v,t,k = domain.matrices(*query,bank)
    a,b,c = op.evidence(query[0],x,v,t)
    near = k.reshape(len(r),n,-1).max(2)
    angle = Angular.fit(bank[0],y,valid).evidence(query[0])
    def predict(side,base,first,merged):
        support = bank[side]
        metric = domain.Metric.fit(domain.similarity(support,support),y,valid)
        cross = domain.similarity(query[side],support)
        initial = add_evidence(domain.revise(base,a,merged,near),angle)
        return contest(initial,first,near,metric.evidence(cross),cross.reshape(len(r),n,-1).max(2),
                       merged,cut)[-1]
    native = predict(1,r,r,c)
    paired = predict(2,(r+p)/2,p,b)
    weight = Trust.calibrate(None,bank[1:],y).weight
    return combine(native,paired,weight),native


def held_views(views,y,ids,rule,stages):
    n = stages[-1]
    if (tuple(stages) not in ((6,), (6,11), (6,11,16), (6,11,16,26),
                                 (6,8), (6,8,11), (6,8,11,16), (6,8,11,16,26)) or
            len(y) not in (4*n,5*n) or not np.array_equal(y,np.repeat(np.arange(n),len(y)//n))):
        raise ValueError('Expected balanced chronological K4/K5 supports')
    cut = stages[-2] if len(stages)>1 else 0
    fitted = [np.full((len(y),n),np.nan) for _ in range(4)]
    for tr,te in physical_folds(y,ids):
        r,p = [early(f,y,ids,rule,stages,tr,te) for f in views]
        a,b = [domain.views(*[fold.subset(f,ii) for f in views]) for ii in (tr,te)]
        mix,native = proxy(a,b,y[tr],r,p,cut)
        for table,values in zip(fitted,(mix,native,r,p),strict=True):
            table[te] = values
    if any(not np.isfinite(v).all() for v in fitted):
        raise ValueError('Incomplete physical folds')
    return tuple(fitted)


def design(base,*early_scores):
    z = normalize(base)
    return z,np.stack([normalize(v)-z for v in early_scores],axis=-1)


def solve(y,base,*early_scores):
    """Minimize temperature-scaled log loss with a unit quadratic penalty at zero."""
    q,x = design(base,*early_scores)
    ids = np.arange(len(q))
    target = np.eye(q.shape[1])[y]
    def objective(w):
        logits = 2*(q+x@w)
        loss = (logsumexp(logits,axis=1)-logits[ids,y]).mean()
        delta = softmax(logits,axis=1)-target
        grad = (2/len(q))*np.einsum('ncp,nc->p',x,delta)
        return loss+.5*float(w@w),grad+w
    res = minimize(objective,np.zeros(x.shape[2]),jac=True,method='L-BFGS-B',
                   bounds=[(-1.,1.)]*x.shape[2],options={'ftol':1.e-8})
    if not res.success or not np.isfinite(res.x).all():
        raise ArithmeticError('Failed support calibration: '+str(res.message))
    return res.x


def apply(base,weight,*early_scores):
    z,x = design(base,*early_scores)
    return z+x@weight


@dataclass(frozen=True)
class Stacking:
    previous: Trust
    weight: np.ndarray
    direct: np.ndarray

    @classmethod
    def fit(cls,previous):
        pair = previous.previous.previous.parent.base
        _,ids,y = domain.labels(pair)
        raw,second = Dual.support(pair.raw,pair.restored)
        views = (raw,dict(second,observed_iq=raw['observed_iq']))
        sequence = tuple(len(h.names) for h in pair.raw.methods)
        mix,native,r,p = held_views(views,y,ids,pair.raw.methods[-1].fixed,sequence)
        return cls(previous,solve(y,mix,r,p),solve(y,native,r))

    def append(self,names,a,b,y,ids,version):
        return self.fit(self.previous.append(names,a,b,y,ids,version))

    def predict_one(self,a,b):
        prev = self.previous.predict_one(a,b)
        r,p = prev['raw'][None],prev['restored'][None]
        v = apply(prev['scores'][None],self.weight,r,p)[0]
        direct = apply(prev['direct'][None],self.direct,r)[0]
        top = np.sort(v)
        prob = softmax(v)
        return dict(prev,scores=v,direct=direct,seed_scores=prev['scores'],native_scores=prev['direct'],
                    coordinate_version=prev['coordinate_version']+'/stack103',
                    early_weights=self.weight.copy(),margin=float(top[-1]-top[-2]),
                    group_margin=float(v[:6].max()-v[6:].max()) if len(v)>6 else None,
                    entropy=float(-prob@np.log(prob.clip(1.e-30))))

    def save(self,path):
        pair = self.previous.previous.previous.parent.base
        names,ids,y = domain.labels(pair)
        with path.open('xb') as f:
            np.savez_compressed(f,names=names,ids=ids,y=y,version=pair.raw.methods[-1].version,
                                weight=self.weight,direct=self.direct)

    @classmethod
    def load(cls,path,previous):
        pair = previous.previous.previous.parent.base
        names,ids,y = domain.labels(pair)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids) or
                    not np.array_equal(d['y'],y) or str(d['version'])!=pair.raw.methods[-1].version
                    or d['weight'].shape!=(2,) or d['direct'].shape!=(1,)
                    or not all(np.isfinite(d[k]).all() for k in ('weight','direct'))):
                raise ValueError('Mismatched stack prefix')
            return cls(previous,d['weight'],d['direct'])

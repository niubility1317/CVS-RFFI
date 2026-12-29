"""Calibrate old-versus-new decisions using fully held-out *new* identities as nonmembers."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .scalr_arrival_only import ArrivalOnly, Evidence, study_features, descriptors, original_only, ARMS
from .scalr_transfer import physical_folds


MORE=('risk_direct','risk_prior','risk_features','risk_peak','risk_strict','risk_tail',
      'risk_unadjusted','risk_paired')
PANEL=(*ARMS,*MORE)


def initial(raw,restored):
    result=original_only(raw,restored)
    result.update({k:result['cold_direct' if k in ('risk_direct','risk_features') else 'cold_paired']
                   for k in MORE})
    return result


def outer_folds(y,ids):
    """One entire identity unseen. All other names also lose the scored physical row."""
    n=int(y.max()+1)
    if n<3 or len(set(ids))!=len(ids) or not np.array_equal(y,np.repeat(np.arange(n),5)):
        raise ValueError('Expected only balanced five-shot arrivals')
    for held in range(n):
        negative=np.array(sorted(np.flatnonzero(y==held),key=lambda i:ids[i]))
        others=np.flatnonzero(y!=held)
        labels=y[others]-(y[others]>held)
        for u,(train,test) in enumerate(physical_folds(labels,np.asarray(ids)[others])):
            yield others[train],labels[train],np.r_[others[test],negative[u]],np.r_[labels[test],-1]


def winners(logits,evidence):
    first=logits.argmax(1)
    row=np.arange(len(logits))
    best=logits[row,first]
    gap=best-np.partition(logits,-2,axis=1)[:,-2]
    v=np.column_stack((best,gap,evidence[row,first,0],evidence[row,first,2]))
    return v,first


def trials(bank,ids):
    y=np.repeat(np.arange(len(ids)//5),5)
    panels=[[],[]]
    for tr,labels,te,truth in outer_folds(y,ids):
        training=tuple(v[tr] for v in bank[:3])
        testing=tuple(v[te] for v in bank[:3])
        params=study_features(training,labels,np.asarray(ids)[tr])
        values=Evidence.fit(training,labels).measure(testing)
        for column,store in enumerate(panels):
            w,b=params[column]
            z=values[column]
            v,first=winners(z@w+b,z)
            store.append((v,first==truth,truth<0))
    return tuple(tuple(np.concatenate(x) for x in zip(*rows,strict=True)) for rows in panels)


def fit_ratio(x,hit,negative):
    if not hit.any() or not negative.any() or np.any(negative&hit) or not np.isfinite(x).all():
        raise ValueError('Unusable held-out predictions')
    # A wrong new name has zero reward on either side. Omit its loss, preserving
    # the original correct proportion in the positive mass, not just its rank.
    weight=.5*(hit.astype(float)/(~negative).sum()+negative.astype(float)/negative.sum())
    mu=np.average(x,axis=0,weights=weight)
    sd=np.sqrt(np.average((x-mu)**2,axis=0,weights=weight)).clip(1.e-8)
    z=(x-mu)/sd
    def objective(v):
        a=z@v[:-1]+v[-1]
        r=weight*(expit(a)-hit)
        return float(weight@(np.logaddexp(0,a)-a*hit)+.01*(v[:-1]@v[:-1])),np.r_[z.T@r+.02*v[:-1],r.sum()]
    result=minimize(objective,np.zeros(x.shape[1]+1),jac=True,method='L-BFGS-B',
                    bounds=[(0,None)]*x.shape[1]+[(None,None)])
    if not result.success or not np.isfinite(result.x).all():
        raise ArithmeticError(result.message)
    coef=result.x[:-1]/sd
    return coef,float(result.x[-1]-mu@coef)


@dataclass(frozen=True)
class Gate:
    full: tuple
    peak: tuple
    cutoff: float

    @classmethod
    def fit(cls,x,hit,negative):
        full=fit_ratio(x,hit,negative)
        peak=fit_ratio(x[:,:1],hit,negative)
        values=x[negative]@full[0]+full[1]
        return cls(full,peak,float(np.quantile(values,.95,method='higher')))

    def score(self,logits,evidence):
        v,_=winners(logits,evidence)
        return v@self.full[0]+self.full[1],v[:,:1]@self.peak[0]+self.peak[1]


def route(original,added,benefit,*,strict=False):
    """Only a per-group shift. It cannot change either within-group ordering."""
    peak=original.max(1) if strict else np.zeros(len(original))
    return np.column_stack((original,added-added.max(1,keepdims=True)+(benefit+peak)[:,None]))


@dataclass(frozen=True)
class HeldOut(ArrivalOnly):
    gates: tuple
    primary='risk_paired'
    direct_key='risk_direct'
    version='class_holdout'

    @classmethod
    def fit(cls,names,ids,sid,records):
        base=ArrivalOnly.fit(names,ids,sid,records)
        tables=trials(records,base.ids)
        return cls(**vars(base),gates=tuple(Gate.fit(*v) for v in tables))

    def evaluate(self,a,b):
        out=super().evaluate(a,b)
        raw=out['cold_direct']
        paired=out['cold_paired']
        objects=self.metric.measure(descriptors(a,b))
        original,restored=raw[:,:6],paired[:,:6]
        direct,dual=raw[:,6:]+np.log(6),paired[:,6:]+np.log(6)
        left,_=self.gates[0].score(direct,objects[0])
        right,top=self.gates[1].score(dual,objects[1])
        out.update(risk_direct=route(original,direct,left),risk_prior=route(restored,direct,left),
                   risk_features=route(original,dual,right),risk_peak=route(restored,dual,top),
                   risk_strict=route(restored,dual,right,strict=True),
                   risk_tail=route(restored,dual,right-self.gates[1].cutoff,strict=True),
                   risk_unadjusted=route(out['cold_unadjusted'][:,:6],dual,right),
                   risk_paired=route(restored,dual,right))
        return out

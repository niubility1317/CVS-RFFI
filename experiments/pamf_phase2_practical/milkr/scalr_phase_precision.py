"""Estimate per-record phase precision for one-shot registration from repeated correlations."""
from dataclasses import dataclass
import numpy as np

from . import scalr_rephase as ph
from .scalr_shared_budget import SharedBudget
from .scalr_head_response import within
from .scalr_subband import normalize
from .scalr_wave import project


PRECISION=('precision_direct','precision_six','precision_shared','precision_support',
           'precision_packet','precision_free','precision_within','precision')


def measure(x,op):
    """Cluster derivative contributions by position modulo the learned fundamental period."""
    profile=ph.parent.Profile(op.delays,op.window)
    phase,z=ph.transform(x,profile,op.lags,op.template)
    period=int(op.delays[1]-op.delays[0])
    if period<2 or (op.lags%period).any():
        raise ValueError('Expected repeated correlations on a common period')
    spans=np.eye(period)[np.arange(x.shape[1])%period]
    slope=np.zeros((len(x),period))
    curvature=np.zeros(len(x))
    for lag,h in zip(op.lags,op.template,strict=True):
        t=z[:,lag:]*z[:,:-lag].conj()*h[:-lag]
        slope+=lag*(t.imag@spans[:-lag])
        curvature+=lag**2*t.real.sum(1)
    centered=slope-slope.mean(1,keepdims=True)
    error=op.delays[0]*np.sqrt(period/(period-1))*np.linalg.norm(centered,axis=1)
    # Two is the greatest possible chord distance. A flat template carries no precision.
    error=np.divide(error,curvature,out=np.full(len(x),2.),where=curvature>1.e-9)
    return phase,error.clip(0.,2.)


def circular(distance,scale):
    """Wrapped Cauchy density with respect to d(angle)/(2*pi), in chord coordinates."""
    return scale*np.sqrt(4.+scale**2)/(scale**2+distance**2)


@dataclass(frozen=True)
class Precision:
    operator: object
    spread: np.ndarray
    typical: float

    @classmethod
    def fit(cls,op,support,donors):
        if not 6<=donors<=len(support):
            raise ValueError('Wrong one-shot donor set')
        phase,spread=measure(support,op)
        if not np.allclose(phase,op.phase,rtol=1.e-8,atol=1.e-8):
            raise ValueError('Phase references do not match this bank')
        return cls(op,spread,max(float(np.median(spread[:donors])),1.e-5))

    def evidence(self,x):
        phase,error=measure(x,self.operator)
        distance=abs(phase[:,None]-self.operator.phase[None,:])
        broad=circular(distance,self.operator.width)
        def contrast(a,b):
            scale=np.sqrt(a**2+b**2+self.typical**2)
            return circular(distance,scale)/broad
        def shrink(r):
            return np.log(.5+.5*r)
        q=error[:,None]
        s=self.spread[None,:]
        r=contrast(q,s)
        return dict(adapt=shrink(r),free=np.log(r),shared=shrink(contrast(self.typical,self.typical)),
                    support=shrink(contrast(self.typical,s)),packet=shrink(contrast(q,self.typical)))


@dataclass(frozen=True)
class PhasePrecision:
    registration: SharedBudget
    full: Precision
    original: Precision

    @classmethod
    def prepare(cls,state):
        if state.k!=1 or len(state.ids)!=len(state.names) or len(set(state.ids))!=len(state.ids):
            raise ValueError('One physical support required per enrolled identity')
        x=state.combined.support[0]
        joint,old=state.members[0].blocks[-1].changes
        return cls(state,Precision.fit(joint,x,len(x)),Precision.fit(old,x,6))

    @classmethod
    def load(cls,folder,n,splits):
        return cls.prepare(SharedBudget.load(folder,n,splits))

    def evaluate(self,a,b):
        out=self.registration.evaluate(a,b)
        x=project(a['observed_iq'])
        s=normalize(out['pooled'])
        e=self.full.evidence(x)
        out.update(precision_direct=normalize(out['pooled_direct'])+e['adapt'],
                   precision_six=s+self.original.evidence(x)['adapt'],
                   precision_shared=s+e['shared'],precision_support=s+e['support'],
                   precision_packet=s+e['packet'],precision_free=s+e['free'],
                   precision_within=within(s,e['adapt']),precision=s+e['adapt'])
        return out

    def predict_one(self,a,b):
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError('Expected one received packet')
        values=self.evaluate(a,b)
        s=values['precision'][0]
        names=self.registration.names
        order=tuple(sorted(range(len(s)),key=lambda i:(-s[i],names[i])))
        return dict(classes=names,winner=names[order[0]],scores=s,direct=values['precision_direct'][0],
                    raw=values['raw'][0],restored=values['pagr'][0],candidate_order=order,
                    coordinate_version='aligned/phase_precision/'+self.registration.sid,
                    margin=float(s[order[0]]-s[order[1]]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(names)>6 else None,
                    rejection_enabled=False)

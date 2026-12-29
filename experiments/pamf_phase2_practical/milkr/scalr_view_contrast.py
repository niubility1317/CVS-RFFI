"""Receiver-local one-shot adaptation using paired descriptions of the same packet.

No independent same-device repeats are assumed. Only within-packet changes induced
by phase aggregation and restoration supply the nuisance directions.
"""
from dataclasses import dataclass
import numpy as np

from . import scalr_rephase as phase
from .scalr_paired_metric import views
from .scalr_subband import normalize,windows
from .scalr_spectral_domain import unit
from .scalr_shared_budget import SharedBudget
from .scalr_native_refresh import adjust


EXTRA=('view_direct','view_six','view_mean','view_neural','view_physical','view_new',
       'view_no_angle','view_metric')


def descriptions(*sides):
    """Two orbit summaries for each branch, not additional enrolled examples."""
    if len(sides) not in (1,2) or any(z.shape!=(len(sides[0]),7,128) for z in sides):
        raise ValueError('Expected seven paired C4/C8 branches')
    # The first four branches are SIG-TIME and z_id. The other three are time, frequency and PA.
    return np.stack([unit(z[:,:,start:start+64]).reshape(len(z),-1)/np.sqrt(7.)
                     for z in sides for start in (0,64)],axis=1)


@dataclass(frozen=True)
class ViewMetric:
    center: np.ndarray
    support: np.ndarray
    changes: np.ndarray
    inverse: np.ndarray

    @classmethod
    def fit(cls,records,take):
        if (records.ndim!=3 or records.shape[1] not in (2,4) or take.dtype!=np.bool_ or
                take.shape!=(len(records),) or not take.any() or not np.isfinite(records).all()):
            raise ValueError('Invalid roster or donor selection')
        m=records.mean(1)
        origin=m[take].mean(0)
        d=(records[take]-m[take,None,:]).reshape(-1,records.shape[-1])
        gram=d@d.T
        strength=.1*np.trace(gram)/(int(take.sum())*(records.shape[1]-1))
        # If the two descriptions coincide, the correction is exactly zero.
        if strength<=1.e-14:
            d=d[:0]
            inverse=gram[:0,:0]
        else:
            inverse=np.linalg.solve(gram+strength*np.eye(len(d)),np.eye(len(d)))
        return cls(origin,m-origin,d,inverse)

    def match(self,observed):
        q=observed.mean(1)-self.center
        v=self.support
        clean=unit(q)@unit(v).T
        def subtract(z):
            return z-((z@self.changes.T)@self.inverse)@self.changes
        a,b=subtract(q),subtract(v)
        qn=np.sqrt((q*a).sum(1).clip(1.e-14))
        sn=np.sqrt((v*b).sum(1).clip(1.e-14))
        return (a@v.T)/(qn[:,None]*sn[None,:]),clean


@dataclass(frozen=True)
class OneShot:
    registration: SharedBudget
    paired: ViewMetric
    direct: ViewMetric
    original: ViewMetric
    raw_windows: np.ndarray

    @classmethod
    def prepare(cls,state):
        if state.k!=1 or len(state.ids)!=len(state.names) or len(set(state.ids))!=len(state.ids):
            raise ValueError('Require exactly one physical support per enrolled identity')
        x,v,r=state.combined.support
        keep=np.ones(len(x),bool)
        pair=descriptions(v,r)
        return cls(state,ViewMetric.fit(pair,keep),ViewMetric.fit(descriptions(v),keep),
                   ViewMetric.fit(pair,np.arange(len(x))<6),next(windows(x)).conj().swapaxes(1,2))

    @classmethod
    def load(cls,folder,n,splits):
        return cls.prepare(SharedBudget.load(folder,n,splits))

    def evaluate(self,a,b):
        state=self.registration
        scores=state.evaluate(a,b)
        x,v,r=views(a,b)
        pair=descriptions(v,r)
        paired,plain=self.paired.match(pair)
        direct,_=self.direct.match(descriptions(v))
        six,_=self.original.match(pair)
        op=state.members[0].blocks[-1].changes[0]
        u,_=phase.transform(x,phase.parent.Profile(op.delays,op.window),op.lags,op.template)
        dist=abs(u[:,None]-op.phase[None,:])/op.width
        angle=normalize(-np.log1p(dist**2))
        w=next(windows(x))
        native=(abs(w@self.raw_windows)**4).mean(0)
        spectral=state.combined.profiles[0][1].match(w)[0]
        local=.5*(normalize(native)+normalize(spectral))
        def evidence(g):
            return (normalize(g)+angle+local)/3
        extra=evidence(paired)
        base=normalize(scores['pooled'])
        scores.update(view_direct=normalize(scores['pooled_direct'])+evidence(direct),
                      view_six=base+evidence(six),view_mean=base+evidence(plain),
                      view_neural=base+normalize(paired),view_physical=base+.5*(angle+local),
                      view_new=adjust(base,extra,1.),view_no_angle=base+.5*(normalize(paired)+local),
                      view_metric=base+extra)
        return scores

    def predict_one(self,a,b):
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError('Expected one packet')
        values=self.evaluate(a,b)
        s=values['view_metric'][0]
        names=self.registration.names
        order=tuple(sorted(range(len(s)),key=lambda j:(-s[j],names[j])))
        return dict(classes=names,scores=s,direct=values['view_direct'][0],candidate_order=order,
                    winner=names[order[0]],coordinate_version='aligned/view_metric/'+self.registration.sid,
                    raw=values['raw'][0],restored=values['pagr'][0],margin=float(s[order[0]]-s[order[1]]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    rejection_enabled=False)

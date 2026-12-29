"""Condition the frozen six-way head on the current receiver's enrolled roster.

A new support supplies a probability vector over the six source names. Its
contribution to the background is the same as that of any other name.
"""
from dataclasses import dataclass

import numpy as np

from .scalr_shared_budget import SharedBudget
from .scalr_subband import normalize


RESPONSE = ('response_direct','response_flat','response_old','response_new',
            'response_mean','response_free','response_empirical','response')


def codebook(p, *, flat=False, empirical=False):
    if (p.ndim!=2 or p.shape[1]!=6 or len(p)<6 or not np.isfinite(p).all()
            or np.any(p<0) or not np.allclose(p.sum(1),1.)):
        raise ValueError('Expected one normalized six-way response per registered name')
    # The first six positions follow the frozen source head's aligned column order.
    codes=p.copy()
    if not empirical:
        codes[:6]=np.eye(6)
    prior=np.full(6,1./6) if flat else codes.mean(0)
    return codes/prior.clip(min=1.e-12)


def log_match(p,book):
    # Average the likelihood ratio with the neutral factor before taking logs.
    return np.log(.5+.5*(p@book.T))


def within(scores,evidence,*,old=True,new=True):
    """Keep each group's peak, including its exact old/new tie behaviour."""
    if evidence.shape!=scores.shape or scores.shape[1]<6:
        raise ValueError('Mismatched class columns')
    tie=np.zeros(len(scores),bool)
    if scores.shape[1]>6:
        tie=scores[:,:6].max(1)==scores[:,6:].max(1)
    result=scores.copy()
    for span,enable in ((slice(0,6),old),(slice(6,None),new)):
        if enable and scores[:,span].shape[1]:
            sub=scores[:,span]+evidence[:,span]
            shifted=(sub-sub.max(1,keepdims=True))+scores[:,span].max(1,keepdims=True)
            result[~tie,span]=shifted[~tie]
    return result


@dataclass(frozen=True)
class HeadResponse:
    registration: SharedBudget
    direct: np.ndarray
    restored: np.ndarray
    flat: np.ndarray
    mean: np.ndarray
    empirical: np.ndarray

    @classmethod
    def prepare(cls,state):
        if state.k!=1 or len(state.ids)!=len(state.names) or len(set(state.ids))!=len(state.ids):
            raise ValueError('Need one distinct physical support per name')
        a,b=(m.blocks[-1].features['teacher_probs'] for m in state.members)
        if len(a)!=len(state.ids) or len(b)!=len(a):
            raise ValueError('Unaligned support records')
        return cls(state,codebook(a),codebook(b),codebook(b,flat=True),
                   codebook(.5*(a+b)),codebook(b,empirical=True))

    @classmethod
    def load(cls,folder,n,splits):
        return cls.prepare(SharedBudget.load(folder,n,splits))

    def evaluate(self,a,b):
        out=self.registration.evaluate(a,b)
        x,y=a['teacher_probs'],b['teacher_probs']
        z=normalize(out['pooled'])
        w=normalize(out['pooled_direct'])
        extra=log_match(y,self.restored)
        out.update(response_direct=within(w,log_match(x,self.direct)),
                   response_flat=within(z,log_match(y,self.flat)),
                   response_old=within(z,extra,new=False),
                   response_new=within(z,extra,old=False),
                   response_mean=within(z,log_match(.5*(x+y),self.mean)),
                   response_free=z+extra,
                   response_empirical=within(z,log_match(y,self.empirical)),
                   response=within(z,extra))
        return out

    def predict_one(self,a,b):
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError('Expected one physical packet')
        rows=self.evaluate(a,b)
        s=rows['response'][0]
        names=self.registration.names
        order=tuple(sorted(range(len(s)),key=lambda j:(-s[j],names[j])))
        return dict(classes=names,scores=s,direct=rows['response_direct'][0],candidate_order=order,
                    winner=names[order[0]],coordinate_version='aligned/head_response/'+self.registration.sid,
                    raw=rows['raw'][0],restored=rows['pagr'][0],margin=float(s[order[0]]-s[order[1]]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    rejection_enabled=False)

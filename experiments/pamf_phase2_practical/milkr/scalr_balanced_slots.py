"""Balanced five-record learners and exact marginalization of five-of-ten peaks."""
from dataclasses import dataclass
from math import comb

import numpy as np

from .scalr_arrival_budget import Arrivals, MixedGallery, SharedBudget, inputs_for, prepare, subset
from .scalr_paired_metric import views


ARMS=('two_raw','two_pagr','new_direct','new_more','new_blocks',
      'slot_early','slot_early_direct','slot_exact','slot_exact_direct',
      'slot_mean','slot_mean_direct','raw','pagr','slot_direct','slot_paired')


def incidence():
    """Ten triples on six vertices. Choose one triple from each complementary pair."""
    cycle=[{0,1+i,1+(i+1)%5} for i in range(5)]
    other=[set(range(6))-{0,1+i,1+(i+2)%5} for i in range(5)]
    return tuple(tuple(i for i,points in enumerate(cycle+other) if v in points)
                 for v in range(6))


SLOTS=incidence()
WEIGHT=np.array([comb(rank,4) for rank in range(4,10)],dtype=float)/comb(10,5)


def all_subsets(z,counts):
    """Mean maximum over a uniform five-subset of a device, without replacement."""
    if (len(counts)<6 or np.any(counts[:6]!=5) or np.any(counts[6:]!=10)
            or z.shape[-1]!=counts.sum()):
        raise ValueError('Expected five original records followed by ten per arrival')
    left=z[...,:30].reshape(*z.shape[:-1],6,5).max(-1)
    if len(counts)==6:
        return left
    right=z[...,30:].reshape(*z.shape[:-1],len(counts)-6,10)
    return np.concatenate((left,np.sort(right,axis=-1)[...,4:]@WEIGHT),axis=-1)


class AllSubsets(MixedGallery):
    aggregate=staticmethod(all_subsets)


def extend_view(prev, names, inputs, ids, rule, sid, slots):
    start=len(prev.names)
    ix=(np.arange(len(names))[:,None]*10+np.asarray(slots)).ravel()
    y=np.repeat(np.arange(start,start+len(names)),5)
    return SharedBudget.extend(prev,5,names,tuple(subset(f,ix) for f in inputs),y,
                               np.asarray(ids)[ix],rule,sid)


@dataclass(frozen=True)
class Balanced(Arrivals):
    exact: MixedGallery
    alternate: tuple
    extra_models: tuple

    @property
    def primary(self):
        return self

    @classmethod
    def extend(cls, previous, names, inputs, labels, ids, rule, sid):
        state=Arrivals.extend(previous,names,inputs,labels,ids,rule,sid)
        if previous is None:
            extra=()
            exact=state.gallery
        else:
            # The original first block is vertex zero. Vertex one through five
            # reuse the same six incumbents. The old two-block control is separate.
            prior=previous.alternate or (previous.first,)*5
            extra=tuple(extend_view(bank,names,inputs,ids,rule,sid,slots)
                        for bank,slots in zip(prior,SLOTS[1:],strict=True))
            exact=AllSubsets.fit(state.gallery.support,state.gallery.counts)
        return cls(state.first,state.second,state.ids,state.gallery,state.models,exact,
                   extra,tuple(prepare(bank) for bank in extra))

    def evaluate(self,a,b,*,controls=True):
        packet=views(a,b)
        first=self.models[0].prefix_batch(a,b)
        members=(first,)+tuple(m.prefix_batch(a,b) for m in self.extra_models)
        source,vote=inputs_for(members)
        result=self.exact.predict(packet,source,self.cut,vote)
        out=dict(slot_paired=result['pooled'],slot_direct=result['pooled_direct'],
                 raw=source['raw'],pagr=source['pagr'])
        if not controls:
            return out
        two=(first,self.models[-1].prefix_batch(a,b)) if self.cut else (first,)
        prev,poll=inputs_for(two)
        old=self.gallery.predict(packet,prev,self.cut,poll)
        early=self.gallery.predict(packet,source,self.cut,vote)
        late=self.exact.predict(packet,prev,self.cut,poll)

        def independently(bank,part):
            src,voter=inputs_for((part,))
            return bank.combined.predict(packet,src,self.cut,voter,matched=part[3])

        individual=[independently(bank,r) for bank,r in
                    zip((self.first,)+self.alternate,members,strict=True)]
        single=individual[0]['pooled']
        if self.cut:
            single=.5*(single+independently(self.second,two[1])['pooled'])
        out.update(two_raw=prev['raw'],two_pagr=prev['pagr'],
                   new_direct=old['pooled_direct'],new_more=old['pooled'],new_blocks=single,
                   slot_early=early['pooled'],slot_early_direct=early['pooled_direct'],
                   slot_exact=late['pooled'],slot_exact_direct=late['pooled_direct'],
                   slot_mean=np.mean([p['pooled'] for p in individual],axis=0),
                   slot_mean_direct=np.mean([p['pooled_direct'] for p in individual],axis=0))
        return out

    def predict_one(self,a,b):
        if any(len(q['observed_iq'])!=1 for q in (a,b)):
            raise ValueError('Expected one physical packet')
        data=self.evaluate(a,b,controls=False)
        result=self.first.packet_result(dict(data,pooled=data['slot_paired'],pooled_direct=data['slot_direct']))
        result['coordinate_version']='aligned/balanced-slots/'+self.first.sid+'/O5N10'
        return result

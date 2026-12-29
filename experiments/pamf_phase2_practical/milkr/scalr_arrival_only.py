"""C0 registration. Only new devices have target-domain enrollment observations."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import scalr_rephase as phase
from .scalr_cold import Cold,coordinates,calibrate
from .scalr_transfer import physical_folds
from .scalr_paired_metric import Domain,matrices,views


ARMS=('identity','joint','contrast','recovered','cold_direct','cold_prior','cold_features',
      'cold_mean','cold_equal','cold_plain','cold_unadjusted','cold_paired')
STAGES=(0,5,10,20)


def descriptors(a,b):
    raw=a['teacher_probs']
    recovered=b['teacher_probs']
    for p in (raw,recovered):
        if (p.shape!=(len(a['observed_iq']),6) or np.any(p<0) or not np.isfinite(p).all()
                or not np.allclose(p.sum(1),1.)):
            raise ValueError('Expected the six fixed source-head probabilities')
    return (*views(a,b),raw,recovered,coordinates(a),coordinates(b))


def original_log(p,background=None):
    """Six-way posterior. A uniform background leaves the source ranking unchanged."""
    if background is not None:
        p=p/np.sqrt(background)
        p=p/p.sum(1,keepdims=True)
    return np.log(p.clip(min=1.e-12))


def original_only(p,r):
    return {name:original_log(p if name in ('identity','joint','contrast','cold_direct','cold_features')
                              else .5*(p+r) if name=='cold_mean' else r) for name in ARMS}


@dataclass(frozen=True)
class Evidence:
    bank: tuple
    domain: Domain
    k: int

    @classmethod
    def fit(cls,records,y):
        x=records[0]
        bank=records[:3]
        args=matrices(*bank,bank)
        op=Domain.fit(x,y,np.ones(len(y),bool),*args[:3])
        return cls(bank,op,len(y)//(int(y.max())+1))

    def measure(self,records):
        physical,raw,both,local=matrices(*records[:3],self.bank)
        op=self.domain
        x=records[0]
        aligned,joint,direct=op.evidence(x,physical,raw,both)
        angle,_=phase.transform(x,phase.parent.Profile(op.delays,op.window),op.lags,op.template)
        def grouped(v):
            return v.reshape(len(x),-1,self.k)
        delta=abs(angle[:,None]-op.phase_train[None,:])/op.width
        tail=np.log(grouped(1/(1+delta**2)).mean(2).clip(min=1.e-12))
        def encode(metric,sim,local_term=aligned):
            peak=grouped(local*(.5+.5*sim)).max(2)
            return np.stack([metric,local_term,peak,tail],axis=2)
        # Plain is an ablation of the two within-class metrics only.
        return (encode(direct,raw),encode(joint,both),
                encode(grouped(both).mean(2),both,grouped(local).mean(2)))


def study_features(records,y,ids):
    out=[np.full((len(y),int(y.max()+1),4),np.nan) for _ in range(3)]
    for train,test in physical_folds(y,ids):
        ref=Evidence.fit(tuple(x[train] for x in records[:3]),y[train])
        values=ref.measure(tuple(x[test] for x in records[:3]))
        for dst,block in zip(out,values,strict=True):
            dst[test]=block
    if any(not np.isfinite(m).all() for m in out):
        raise ValueError('Incomplete held-support calibration')
    return tuple(calibrate(v,y) for v in out)


@dataclass(frozen=True)
class ArrivalOnly:
    primary='cold_paired'
    direct_key='cold_direct'
    version='arrival_only'

    names: tuple
    ids: tuple
    sid: str
    records: tuple
    metric: Evidence
    weights: tuple
    base: dict
    backgrounds: tuple

    @classmethod
    def fit(cls,names,ids,sid,records):
        n=len(names)-6
        if (n not in STAGES[1:] or len(set(names))!=len(names) or len(set(ids))!=len(ids)
                or len(ids)!=5*n or len(records)!=7 or any(len(v)!=len(ids) for v in records)):
            raise ValueError('Only the current new identities may supply physical observations')
        names,ids=tuple(names),tuple(ids)
        y=np.repeat(np.arange(n),5)
        weights=study_features(records,y,ids)
        metric=Evidence.fit(records,y)
        base={}
        for mode in ('identity','joint','contrast','recovered'):
            recovered=mode=='recovered'
            base[mode]=Cold.append(names,records[6 if recovered else 5],y+6,ids,
                    'contrast' if recovered else mode,'PGT2_F' if recovered else 'S0Q0',sid)
        # One unit of mass per old name, one per new identity, regardless of channel.
        def prior(x):
            return (1+x.reshape(n,5,6).mean(1).sum(0))/(6+n)
        p,r=records[3:5]
        return cls(names,ids,sid,records,metric,weights,base,
                   (prior(p),prior(r),prior(.5*(p+r))))

    @classmethod
    def append(cls,previous,names,ids,sid,y,a,b):
        start=len(previous.names) if previous else 6
        now=len(names)
        ids=tuple(map(str,ids))
        if ((start,now) not in ((6,11),(11,16),(16,26)) or len(ids)!=5*(now-start)
                or not np.array_equal(y,np.repeat(np.arange(start,now),5)) or
                (previous is not None and (previous.names!=tuple(names[:start]) or
                 sid==previous.sid or set(previous.ids).intersection(ids)))):
            raise ValueError('Expect five distinct records of each arriving class, starting after the old roster')
        new=descriptors(a,b)
        if previous is not None:
            new=tuple(np.concatenate((x,z)) for x,z in zip(previous.records,new,strict=True))
            ids=previous.ids+ids
        return cls.fit(names,ids,sid,new)

    def evaluate(self,a,b):
        records=descriptors(a,b)
        p,r=records[3:5]
        out={key:m.predict(records[6 if key=='recovered' else 5],r if key=='recovered' else p)[0]
             for key,m in self.base.items()}
        direct,paired,plain=[v@w+offset for v,(w,offset) in
                             zip(self.metric.measure(records),self.weights,strict=True)]
        left=original_log(p,self.backgrounds[0])
        right=original_log(r,self.backgrounds[1])
        mean=original_log(.5*(p+r),self.backgrounds[2])
        def combine(old,added,group=6):
            return np.column_stack((old,added-np.log(group)))
        out.update(cold_direct=combine(left,direct),cold_prior=combine(right,direct),
                   cold_features=combine(left,paired),cold_mean=combine(mean,paired),
                   cold_equal=combine(right,paired,len(self.names)-6),cold_plain=combine(right,plain),
                   cold_unadjusted=combine(original_log(r),paired),cold_paired=combine(right,paired))
        return out

    def predict_one(self,a,b):
        if any(len(v['observed_iq'])!=1 for v in (a,b)):
            raise ValueError('Expected a single received observation')
        z=self.evaluate(a,b)
        s=z[self.primary][0]
        order=tuple(sorted(range(len(s)),key=lambda i:(-float(s[i]),self.names[i])))
        return dict(classes=self.names,winner=self.names[order[0]],candidate_order=order,
                    scores=s,direct=z[self.direct_key][0],old_support=0,
                    margin=float(s[order[0]]-s[order[1]]),
                    group_margin=float(s[:6].max()-s[6:].max()),
                    coordinate_version='aligned/'+self.version+'/'+self.sid,rejection_enabled=False)

    def save(self,path):
        with Path(path).open('xb') as stream:
            np.savez_compressed(stream,names=self.names,ids=self.ids,sid=self.sid,
                                **{f'v{i}':v for i,v in enumerate(self.records)})

    @classmethod
    def load(cls,path,sid):
        with np.load(path,allow_pickle=False) as d:
            if str(d['sid'])!=sid:
                raise ValueError('Wrong registration prefix')
            return cls.fit(tuple(d['names']),tuple(d['ids']),sid,tuple(d[f'v{i}'] for i in range(7)))

"""R117 over cyclic histories of the *already enrolled* five-device blocks."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np

from .scalr_cohort import subset
from .scalr_head_response import within
from .scalr_native_refresh import BASE
from .scalr_originals import Originals
from .scalr_pagr_fusion import Dual
from .scalr_paired_metric import Transfer,labels
from .scalr_pool_steer import Steering
from .scalr_continuity import Continuity
from .scalr_trust import Trust
from .scalr_stacking import Stacking
from .scalr_memory import Memory
from .scalr_subband import normalize


ADDED=('rotate_1','rotate_2','rotate_3','rotate_half','order_median','order_within',
       'order_direct','order_mean')
ARMS=(*BASE,*ADDED)


def schedules(n):
    if n not in (0,5,10,20):
        raise ValueError('Expected the four-stage registration sequence')
    base=np.arange(6)
    added=np.arange(6,6+n)
    return np.stack([np.r_[base,np.roll(added,-5*j)] for j in range(max(1,n//5))])


def combine(paired,direct):
    """Input columns already refer to the external roster. No cross-packet operations."""
    if paired.ndim!=3 or paired.shape!=direct.shape or paired.shape[0]!=len(schedules(paired.shape[-1]-6)):
        raise ValueError('Incomplete or misaligned order panel')
    count=len(paired)
    x=normalize(paired)
    y=normalize(direct)
    average=x.mean(0)
    return dict(rotate_1=paired[1%count],rotate_2=paired[2%count],rotate_3=paired[3%count],
                rotate_half=.5*(x[0]+x[count//2]),order_median=np.median(x,axis=0),
                order_within=within(x[0],average-x[0]),order_direct=y.mean(0),order_mean=average)


def rotate(parent,initial,order,version):
    """Refit the same R117 chain for the supplied prefix, without touching later identities."""
    names,ids,_=labels(parent)
    a,b=Dual.support(parent.raw,parent.restored)
    b=dict(b,observed_iq=a['observed_iq'])
    left,right=initial.raw,initial.restored
    begin=6
    for end in (11,16,26):
        if end>len(names):
            break
        idx=order[begin:end]
        take=(5*idx[:,None]+np.arange(5)).ravel()
        new=tuple(names[i] for i in idx)
        y=np.repeat(np.arange(begin,end),5)
        sid=version+'/'+str(end)
        left=left.append(new,subset(a,take),y,ids[take],version='aligned/S0Q0/'+sid)
        right=right.append(new,subset(b,take),y,ids[take],version='aligned/PGT2_F/'+sid)
        begin=end
    state=Dual.fit(left,right,False)
    current,keys,_=labels(state)
    if tuple(current)!=tuple(names[i] for i in order) or not np.array_equal(keys,ids.reshape(-1,5)[order].ravel()):
        raise ValueError('Cyclic schedule changed the enrollment set')
    transfer=Transfer.fit(state,False)
    model=Continuity.fit(Steering.fit(transfer))
    return Originals.fit(Memory(Stacking.fit(Trust.fit(model))))


@dataclass(frozen=True)
class Balanced:
    names: tuple
    ids: tuple
    split: str
    models: tuple

    @classmethod
    def fit(cls,current,initial,split):
        names,ids,y=labels(current)
        old,first,_=labels(initial)
        if (tuple(old)!=tuple(names[:6]) or len(old)!=6 or not np.array_equal(first,ids[:30])
            or not np.array_equal(y,np.repeat(np.arange(len(names)),5))
            or any(h.methods[-1].version!='aligned/'+h.methods[-1].path+'/'+split
                   for h in (current.raw,current.restored))):
            raise ValueError('Mismatched K5 history')
        orders=schedules(len(names)-6)
        models=tuple(rotate(current,initial,order,split+'/cycle'+str(j))
                     for j,order in enumerate(orders[1:],1))
        return cls(tuple(names),tuple(ids),split,models)

    def save(self,path):
        # The frozen per-packet support features already live in the original paired state.
        with Path(path).open('xb') as out:
            np.savez_compressed(out,split=self.split,names=self.names,ids=self.ids,
                                orders=schedules(len(self.names)-6))

    @classmethod
    def load(cls,path,paired_dir,split):
        with np.load(path,allow_pickle=False) as d:
            n=len(d['names'])-6
            if str(d['split'])!=split or not np.array_equal(d['orders'],schedules(n)):
                raise ValueError('Mismatched order recipe')
            current=Dual.load(paired_dir,n)
            names,ids,_=labels(current)
            if tuple(d['names'])!=tuple(names) or not np.array_equal(d['ids'],ids):
                raise ValueError('Mismatched support state')
        return cls.fit(current,Dual.load(paired_dir,0),split)

    def evaluate(self,a,b,first,control):
        from ..scalr_cross_guarded import parent_scores
        if (not np.array_equal(a['observed_iq'],b['observed_iq']) or
            first.shape!=control.shape or first.shape!=(len(a['observed_iq']),len(self.names))):
            raise ValueError('Different physical observation or roster')
        paired=[first]
        direct=[control]
        orders=schedules(len(self.names)-6)
        for order,model in zip(orders[1:],self.models,strict=True):
            values,_=model.evaluate(a,b,*parent_scores(model.previous,a,b))
            inverse=np.argsort(order)
            paired.append(values['originals'][:,inverse])
            direct.append(values['orig_direct'][:,inverse])
        matrix=np.stack(paired)
        scores=combine(matrix,np.stack(direct))
        dev=np.std(normalize(matrix),axis=0)
        return scores,dev

    def predict_one(self,a,b,reference):
        if (len(a['observed_iq'])!=1 or tuple(reference['classes'])!=self.names or
                not reference['coordinate_version'].startswith('aligned/S0Q0/'+self.split+'/') or
                not reference['coordinate_version'].endswith('/originals117')):
            raise ValueError('Need the same single packet and registered R117 reference')
        scores,dev=self.evaluate(a,b,reference['scores'][None],reference['direct'][None])
        v=scores['order_mean'][0]
        order=tuple(sorted(range(len(v)),key=lambda i:(-v[i],self.names[i])))
        winner=order[0]
        return dict(classes=self.names,winner=self.names[winner],candidate_order=order,scores=v,
                    direct=scores['order_direct'][0],order_std=dev[0],
                    margin=float(v[winner]-v[order[1]]),
                    group_margin=float(v[:6].max()-v[6:].max()) if len(v)>6 else None,
                    coordinate_version='aligned/S0Q0/'+self.split+'/balanced130',rejection_enabled=False)

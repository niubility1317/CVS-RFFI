"""Keep the probe day and every template day disjoint while learning verification."""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from .budget_density import packet,train,apply,pool
from .budget_episode import evidence,omit,fields
from .budget_interface import STAGES

FORMAT='opposite-day-v1'
PRIMARY='cross_day'
ARMS=(PRIMARY,'pooled_episode','paired_identity','either_day','shared_identity',
      'earlier_only','later_only','dropped_day','r246','anchor_lr')


def parts(n):
    ids=np.arange(n*20).reshape(n,20)
    return ids[:,:10].ravel(),ids[:,10:].ravel()


def cross_trials(g,n):
    for reg,test in (parts(n),parts(n)[::-1]):
        # Each probe has a genuine reference on the opposite day. All records from its
        # own day stay outside its reference bank, including other people's records.
        yield g[test][:,reg].reshape(n*10,n,10,-1),test//20


def features(h):
    a=h.mean(2)
    peak=np.partition(h,-3,axis=2)[:,:,-3:].mean(2)
    mean=h.mean(axis=(1,2))[:,None]
    sd=np.sqrt(h.var(axis=(1,2))[:,None]+1.e-10)
    # Retain both background-relative evidence and actual distance.
    return np.concatenate((a,peak,(a-mean)/sd,(peak-mean)/sd),axis=-1)


def learn(g,n):
    xs,ys,ep,targets=[],[],[],[]
    for x,y in cross_trials(g,n):
        xs.append(features(x))
        ys.append(np.arange(n)==y[:,None])
        # All impostor episodes have n-1 classes. Average over three deterministic,
        # unrelated omissions in the companion genuine episode.
        for j in range(3):
            other=(y+1+(np.arange(len(y))+j)% (n-1))%n
            ep.extend((omit(x,other),omit(x,y)))
            targets.extend((np.ones(len(y)),np.zeros(len(y))))
    pair=train(np.concatenate(xs),np.concatenate(ys))
    p=fields(np.concatenate(ep))[0]
    target=np.concatenate(targets)
    whole=train(p,target)
    # A membership head with a common offset for every transmitter; the pair model
    # is used only as a second view, never to replace the actual proposed name.
    return whole,pair


def refit(names,ids,x,space):
    names,ids=tuple(names),tuple(ids)
    v=packet(x)
    n=len(names)
    require(n in STAGES and len(set(names))==n and len(ids)==len(v[0])==len(set(ids))==20*n,
            'Need two 10-shot enrollment days per registered transmitter')
    return Detector(names,ids,v,space,learn(evidence(v,v),n))


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    gallery: tuple
    space: str
    calibration: tuple

    fit=staticmethod(refit)

    def score(self,v,proposal,reference,*,space):
        n=len(self.names)
        require(space==self.space and proposal.shape==(len(v[0]),n)
                and reference.shape==(len(v[0]),),'Wrong frozen proposal or packet coordinates')
        matrix=evidence(v,self.gallery)
        trials=[]
        names=[]
        for idx in parts(n):
            block=matrix[:,idx].reshape(len(v[0]),n,10,-1)
            trials.append(apply(fields(block)[0],self.calibration[0]))
            names.append(apply(features(block),self.calibration[1]))
        both=(names[0]+names[1])*.5
        separate=.5*(pool(names[0])+pool(names[1]))
        members=.5*(trials[0]+trials[1])
        joint=pool(both)
        mixture=logsumexp(np.stack(trials),axis=0)-np.log(2.)
        main=.5*(members+joint)
        full=apply(fields(matrix.reshape(len(v[0]),n,20,-1))[0],self.calibration[0])
        result=np.column_stack((main,members,separate,mixture,joint,trials[1],trials[0],
                                full,reference,main))
        require(np.isfinite(result).all(),'Nonfinite two-day evidence')
        return result,both

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,names=self.names,ids=self.ids,space=self.space,format=FORMAT,
                     whole=self.calibration[0],pair=self.calibration[1])

    @classmethod
    def load(cls,path,names,ids,x,space):
        with np.load(path,allow_pickle=False) as f:
            require(tuple(names)==tuple(f['names']) and tuple(ids)==tuple(f['ids'])
                    and str(f['format'])==FORMAT and str(f['space'])==space and len(x[0])==len(ids),
                    'Mismatched two-day snapshot')
            return cls(tuple(names),tuple(ids),packet(x),space,(f['whole'],f['pair']))

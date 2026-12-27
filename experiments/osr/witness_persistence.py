"""Test adverse branch evidence throughout each uninterrupted acceptance interval."""
import numpy as np

from . import admission, branch_correlation as branch, template_exposure, transition
from .branch_correlation import SPACE, DEPTH, encode, extract

VERSION='osr-witness-persistence-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'cross_now','cross_chain','pa_now','pa_chain')
PRIMARY='pa_chain'


def lower_bounds(values):
    if not np.isfinite(values).all():
        raise ValueError('Nonfinite enrollment witnesses')
    k=len(values)//50
    thresholds=np.sort(values,axis=0)[k]
    failures=(values<thresholds).sum(0)
    if (failures>k).any():
        raise ValueError('Held-support screen exceeded its allowance')
    return np.stack((thresholds,failures,np.full(2,k)))


def fit(x,table):
    samples=[]
    n=len(x)
    for f in range(5):
        bank=np.delete(x,f,axis=1)
        core=bank[:,:,:branch.spectral.DEPTH].copy()
        probes=x[:,f,:branch.spectral.DEPTH].copy()
        panel=branch.w.Comparison(core,table)(probes)[1]
        offsets=np.stack([template_exposure.shifts(panel[None],i)[1] for i in range(n)])
        centers=branch.unfold(bank).mean(1,dtype=float)
        witness=branch.similarities(branch.unfold(x[:,f]).astype(float),centers)
        samples.append(branch.margins(panel+offsets,witness)[:,[2,1]])
    return lower_bounds(np.concatenate(samples))


def screen(base,margin,thresholds,previous):
    current=np.minimum(base[:,None],margin-thresholds)
    if previous is None:
        chain=current
    else:
        # Equality is base acceptance, therefore a reset requires strict rejection.
        reset=-previous[:,0]
        reset=np.where(reset==0.,np.nextafter(0.,-np.inf),reset)
        chain=np.minimum(current,np.maximum(previous[:,[2,4]],reset[:,None]))
    return np.column_stack((base,current[:,0],chain[:,0],current[:,1],chain[:,1]))


class Persistence(branch.Correlation):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        state.params[f'screen_{n}']=fit(state.x,state.params['table'])
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                rule=data[f'screen_{n}']
                if (rule.shape!=(3,2) or not np.isfinite(rule).all()
                        or (rule[1]>rule[2]).any() or (rule[2]!=5*n//50).any()):
                    raise ValueError('Invalid adverse witness rule')
                state.params[f'screen_{n}']=rule
        return state

    def replay(self,quartet,stages):
        a=transition.pool(quartet)-self.cuts[-1,0,1,0]
        b=admission.history(quartet,quartet,self.counts,self.cuts[:,0])[:,1]
        prior=previous=None
        start=0
        for i,(n,(h,witness)) in enumerate(zip(self.counts,stages,strict=True)):
            cut=self.cuts[i,3]
            prior=branch.step(h,prior,start,cut,self.params[f'ref_{n}'],self.params[f'shift_{n}'][1],
                              self.params[f'limits_{n}'],self.params[f'wait_{n}'],witness)
            margin=branch.margins(h,witness)[:,[2,1]]
            previous=screen(prior[:,3],margin,self.params[f'screen_{n}'][0],previous)
            start=n
        global_margin=transition.pool(h)-cut[1,0]
        return np.column_stack((a,b,global_margin,previous)),np.column_stack((quartet,h,h,h)),witness

    def trace(self,q):
        quartet,center=self.comparison(q[:,:branch.spectral.DEPTH].copy())
        responses=branch.unfold(q).astype(float)
        stages=((center[:,:n]+self.params[f'shift_{n}'][1],
                 branch.similarities(responses,self.centers[:n])) for n in self.counts)
        return self.replay(quartet,stages)


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Persistence

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]


def cached_replay(root,cfg,state,ids):
    """Use frozen blind per-template responses. Never read a decision or label."""
    stages=[]
    for i,n in enumerate(state.gate.counts):
        with np.load(root.parent/cfg['branch_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            if (str(f['space'])!=SPACE or f['names'].tolist()!=list(state.names[:n])
                    or str(f['split'])!=cfg['splits'][i] or not np.array_equal(f['ids'],ids)
                    or tuple(f['arms'])!=branch.ARMS):
                raise ValueError('Misaligned frozen branch responses')
            evidence=f['evidence'].reshape(len(ids),4,n)
            stages.append((evidence[:,1],f['witness']))
    return state.gate.replay(evidence[:,0],stages)

"""Calibrate recovery only where the new route can change an old rejection."""
import numpy as np

from . import reciprocal_review as old
from .reciprocal_review import SPACE, DEPTH, extract, cached_evidence

VERSION='osr-conditional-recovery-1'
ARMS=('quartet','peak_event','weighted','weighted_event',
      'profile_gate','renew_event','review_event','conditional_event')
PRIMARY='conditional_event'


def cutoff(eligible,limits):
    """If there are no eligible probes, preserve the unconditional cut."""
    count=len(eligible)
    budget=count//50
    if not count:
        return np.array([limits[1],0,0,0])
    if not np.isfinite(eligible).all():
        raise ValueError('Invalid recovery evidence')
    upper=max(limits[0],np.nextafter(np.sort(eligible)[-budget-1],np.inf))
    passed=np.count_nonzero(eligible>=upper)
    if passed>budget:
        raise ValueError('Empirical recovery allowance exceeded')
    return np.array([upper,count,budget,passed])


def waiting_scores(x,table,counts,cuts,params):
    """Remove one TX on both axes and follow each affected version independently."""
    if len(counts)==1:
        return np.empty(0)
    n=len(x)
    values=[]
    for f in range(5):
        comp=old.w.Comparison(np.delete(x,f,axis=1),table)
        panel=comp(x[:,f])[1]
        ref=old.reference(comp)
        for label in range(n):
            start=0
            prev=None
            for j,m in enumerate(counts):
                keep=np.arange(m)!=label
                omit=label if label<m else None
                shift=old.base.shifts(panel[None,:m,:m],omit,True)[1][keep]
                h=panel[label,:m][None,keep]+shift
                bank=ref[:m,:m][keep][:,keep]
                cut=cuts[j,3]
                if m==n:
                    if prev[0,5]>=0 or old.transition.pool(h)[0]<cut[1,0]:
                        break
                    tests,win,_=old.admission.values(h,h,start)
                    if win[0]<0 or (win[0]==0 and not cut[2,5] and tests[0,1]<cut[2,1]):
                        values.append(old.corroboration(h,bank,shift)[0])
                    break
                rules=[params[f'limits_{m}'][0],params[f'wait_{m}'][0]]
                prev=old.step(h,prev,start,cut,bank,shift,rules)
                start=h.shape[1]
    return np.asarray(values)


def step(h,previous,start,cut,profile,shift,thresholds,wait):
    """Column 3 carries the original joint policy, column 5 the new one."""
    before=previous
    if start:
        before=previous.copy()
        before[:,5]=before[:,3]
    out=old.step(h,before,start,cut,profile,shift,thresholds)
    out[:,3]=out[:,5]
    new=old.step(h,previous,start,cut,profile,shift,[thresholds[0],wait[0]])
    out[:,5]=new[:,5]
    return out


class Conditional(old.Review):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        scores=waiting_scores(state.x,state.params['table'],state.counts,state.cuts,state.params)
        state.params[f'wait_{n}']=cutoff(scores,state.params[f'limits_{n}'])
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                a=f[f'wait_{n}']
                if a.shape!=(4,) or not np.isfinite(a).all() or a[3]>a[2] or a[2]!=a[1]//50:
                    raise ValueError('Invalid conditional recovery state')
                state.params[f'wait_{n}']=a
        return state

    def margins(self,quartet,center):
        a=old.transition.pool(quartet)-self.cuts[-1,0,1,0]
        b=old.admission.history(quartet,quartet,self.counts,self.cuts[:,0])[:,1]
        prev=None
        start=0
        for i,n in enumerate(self.counts):
            shift=self.params[f'shift_{n}'][1]
            h=center[:,:n]+shift
            prev=step(h,prev,start,self.cuts[i,3],self.params[f'ref_{n}'],shift,
                      self.params[f'limits_{n}'],self.params[f'wait_{n}'])
            start=n
        return np.column_stack((a,b,prev)),np.column_stack((quartet,h,h,h))


class Membership(old.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Conditional

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]

"""Reconsider old decisions from the current winner's other-template profile."""
import numpy as np

from . import admission, registration_wccn as w, template_exposure as base, transition
from .template_exposure import SPACE, DEPTH, extract, cached_evidence

VERSION = 'osr-reciprocal-review-1'
ARMS = ('quartet','peak_event','weighted','weighted_event',
        'profile_gate','recover_event','review_event','renew_event')
PRIMARY = 'renew_event'


def reference(comparison):
    """Cross-template responses from the retained enrollment records only."""
    x=comparison.bank
    h=comparison(x.reshape(-1,DEPTH,320))[1].reshape(len(x),x.shape[1],len(x))
    profile=h.mean(1)
    np.fill_diagonal(profile,0.)
    return profile


def corroboration(h,profile,shift):
    """Current peak odds plus a centered, off-winner response agreement.

    h is already adjusted. Remove that adjustment for the auxiliary profile.
    Exclude both the proposed TX and the reference template's own response
    when estimating the common background of each column.
    """
    n=len(profile)
    if n<4 or profile.shape!=(n,n) or h.shape[1]!=n:
        raise ValueError('Incomplete comparison bank')
    j=h.argmax(1)
    ix=np.nonzero(np.arange(n)!=j[:,None])[1].reshape(len(j),n-1)
    a=profile[j[:,None],ix]
    b=(h-shift)[np.arange(len(j))[:,None],ix]
    center=(profile.sum(0)[ix]-a-profile.diagonal()[ix])/(n-2)
    a=a-center
    b=b-center
    a-=a.mean(1,keepdims=True)
    b-=b.mean(1,keepdims=True)
    denom=np.linalg.norm(a,axis=1)*np.linalg.norm(b,axis=1)
    rho=np.divide((a*b).sum(1),denom,out=np.zeros(len(j)),where=denom>0)
    return admission.log_odds(h,j)+np.sqrt(n-2)*rho


def held_scores(x,table):
    positive,negative=[],[]
    for f in range(x.shape[1]):
        model=w.Comparison(np.delete(x,f,axis=1),table)
        ref=reference(model)
        panel=model(x[:,f])[1]
        for i,row in enumerate(panel):
            shift=base.shifts(panel[None],i)[1]
            positive.append(corroboration(row[None]+shift,ref,shift)[0])
            keep=np.arange(len(x))!=i
            shift=base.shifts(panel[None],i,True)[1][keep]
            negative.append(corroboration(row[None,keep]+shift,ref[keep][:,keep],shift)[0])
    return np.array(positive),np.array(negative)


def limits(positive,negative):
    if not np.isfinite([positive,negative]).all():
        raise ValueError('Nonfinite calibration')
    k=len(positive)//50
    low=np.sort(positive)[k]
    high=max(low,np.nextafter(np.sort(negative)[-1-k],np.inf))
    audit=np.array([k,(positive<low).sum(),(negative>=high).sum()])
    return np.array([low,high]),audit


def step(h,previous,start,cut,profile,shift,thresholds):
    """Replay four factorial arms. The current global cut always applies."""
    g=transition.pool(h)-cut[1,0]
    z=corroboration(h,profile,shift)
    retain=z-thresholds[0]
    screened=np.minimum(g,retain)
    if not start:
        return np.column_stack((g,g,screened,g,screened,screened))
    tests,win,_=admission.values(h,h,start)
    entry=win if cut[2,5] else np.minimum(win,tests[:,1]-cut[2,1])
    restore=np.minimum(-win,z-thresholds[1])
    old,back,review,both=previous[:,[1,3,4,5]].T
    stay=np.minimum(review,retain)
    return np.column_stack((g,np.minimum(g,np.maximum(old,entry)),screened,
                            np.minimum(g,np.maximum.reduce((back,entry,restore))),
                            np.minimum(g,np.maximum(stay,entry)),
                            np.minimum(g,np.maximum.reduce((np.minimum(both,retain),entry,restore)))))


class Review(base.Exposure):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        table=state.params['table']
        bounds,audit=limits(*held_scores(state.x,table))
        state.params[f'ref_{n}']=reference(state.comparison)
        state.params[f'limits_{n}']=bounds
        state.params[f'budget_{n}']=audit
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for key,shape in [('ref',(n,n)),('limits',(2,)),('budget',(3,))]:
                    name=f'{key}_{n}'
                    value=f[name]
                    if value.shape!=shape or not np.isfinite(value).all():
                        raise ValueError('Invalid enrollment review state')
                    state.params[name]=value
        return state

    def margins(self,quartet,center):
        a=transition.pool(quartet)-self.cuts[-1,0,1,0]
        b=admission.history(quartet,quartet,self.counts,self.cuts[:,0])[:,1]
        prev=None
        start=0
        for i,n in enumerate(self.counts):
            shift=self.params[f'shift_{n}'][1]
            h=center[:,:n]+shift
            prev=step(h,prev,start,self.cuts[i,3],self.params[f'ref_{n}'],shift,
                      self.params[f'limits_{n}'])
            start=n
        return np.column_stack((a,b,prev)),np.column_stack((quartet,h,h,h))


class Membership(base.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Review

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]

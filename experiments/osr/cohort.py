"""Local similarity correction with one test packet and support-only reverse neighborhoods."""
from pathlib import Path

import numpy as np
from scipy.special import expit, softmax

from .expansion import advance, innovation, mixture
from .fusion import extract, logits

VERSION = 'osr-reciprocal-1'
ARMS = ('joint','joint_update','query','query_update',
        'template','template_update','reciprocal','reciprocal_update')
PRIMARY = 'reciprocal_update'


def neighbors(n):
    return int(np.ceil(np.sqrt(n-1)))


def incoming(x,params):
    """A different source device counts once, irrespective of its number of shots."""
    n,k = x.shape[:2]
    h = logits(x.reshape(n*k,43,320),x,params)[0][3].reshape(n,k,n).mean(1)
    np.fill_diagonal(h,-np.inf)
    return np.sort(h,axis=0)[-neighbors(n):].mean(0)


def adjusted(h,bias):
    # Leave j out of the query's neighborhood when scoring j, including at ties.
    k = neighbors(h.shape[1])
    best = np.sort(h,axis=1)[:,-k-1:]
    row = (best[:,1:].sum(1,keepdims=True)-np.maximum(h-best[:,:1],0.))/k
    return np.stack((h,h-.5*row,h-.5*bias,h-.5*(row+bias)),axis=0)


def calibrate(x,params,last):
    n = len(x)
    held = []
    for j in range(5):
        bank = np.delete(x,j,axis=1)
        h = logits(x[:,j],bank,params)[0][3]
        # Neither forward nor reverse neighborhoods use any held-out packet.
        held.append(adjusted(h,incoming(bank,params)))
    cuts = np.zeros((4,2))
    for i,h in enumerate(np.concatenate(held,axis=1)):
        cuts[i,0] = np.quantile(mixture(h),.05)
        if last:
            old = h[np.arange(5*n)%n<last]
            cuts[i,1] = np.quantile(innovation(old,last)[0],.98,method='higher')
    return cuts


class Cohort:
    def __init__(self,x,counts,cuts,bias,params):
        self.x,self.counts,self.cuts,self.bias,self.params = x,counts,cuts,bias,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,43,320) or not len(batch):
            raise ValueError('Expected five paired observations per device')
        if previous is None:
            if len(batch)<3 or params is None or params['table'].shape!=(5,142):
                raise ValueError('Initial gallery or frozen source missing')
            x,counts,cuts,bias = batch.copy(),[],[],[]
        else:
            if params is not None:
                raise ValueError('Frozen parameters cannot change')
            x = np.concatenate((previous.x,batch))
            counts,cuts,bias,params = previous.counts,list(previous.cuts),previous.bias,previous.params
        row = calibrate(x,params,counts[-1] if counts else 0)
        return cls(x,counts+[len(x)],np.stack(cuts+[row]),bias+[incoming(x,params)],params)

    def scores(self,q):
        h = logits(q,self.x,self.params)[0][3]
        if not np.isfinite(h).all():
            raise ValueError('Non-finite paired scores')
        scores = np.empty((len(h),8))
        for i,n in enumerate(self.counts):
            current = adjusted(h[:,:n],self.bias[i])
            for j,values in enumerate(current):
                margin = mixture(values)-self.cuts[i,j,0]
                scores[:,2*j] = margin
                if i:
                    gain,win = innovation(values,self.counts[i-1])
                    margin = advance(scores[:,2*j+1],margin,win,gain-self.cuts[i,j,1],'conditional')
                scores[:,2*j+1] = margin
        return scores,np.concatenate(current,axis=1)

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unknown candidate')
        s,ev = self.scores(feature[None])
        j = ARMS.index(arm)
        v = ev.reshape(4,-1)[j//2]
        # Absolute proxy uses the unadjusted source logits. Normalized scores are not log odds.
        base = ev[0,:len(self.x)]
        known = float(expit(mixture(base[None])[0]))
        hit = known*float(softmax(base)[candidate])
        return dict(candidate=int(candidate),accepted=bool(s[0,j]>=0),margin=float(s[0,j]),version=VERSION,
                    proxy=dict(correct=hit,wrong=known-hit,unknown=1-known),evidence=v.tolist())

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,counts=self.counts,
                     cuts=self.cuts,bias=np.concatenate(self.bias),**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            counts = f['counts'].tolist()
            if (str(f['version'])!=VERSION or counts[-1]!=len(f['support'])
                    or len(f['bias'])!=sum(counts) or f['cuts'].shape!=(len(counts),4,2)):
                raise ValueError('Wrong cohort snapshot')
            bias = np.split(f['bias'],np.cumsum(counts)[:-1])
            return cls(f['support'],counts,f['cuts'],bias,dict(table=f['table']))

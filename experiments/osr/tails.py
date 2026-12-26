"""Order-invariant verifier. Fit impostor tails only from already registered devices."""
from pathlib import Path

import numpy as np

from .preamble import align,features
from .exposure import evaluate
from .transfer import relations
from .expansion import mixture

VERSION = 'osr-tail-1'
PRIMARY = 'local_mix'
ARMS = ('full_ref','fold_mix','local_center','local_peak','local_mix',
        'extreme_null','rank_pooled','rank_split')


def affinity(q,x,params):
    """r11 base_offset without its unused filter solve. Every score is class-local."""
    c,k = x.shape[:2]
    omega = align(x[:,:,-2:].reshape(c*k,2,320))[1].reshape(c,k)
    theta = align(q[:,-2:])[1]
    gap = np.log(1e-4+abs(np.angle(np.exp(1j*(theta[:,None,None]-omega)))))
    a,b = evaluate(relations(q[:,:21],x[:,:,:21]),params)
    z = np.stack([gap.min(2),gap.mean(2),np.median(gap,axis=2),a,b],axis=2)
    w = params['coeff'][4]
    return z@w[[0,1,2,9,10]]+w[-1]


def tail_fit(scores):
    """Negative probes in columns. Each row is one held-shot probe against all peers."""
    n,c = scores.shape
    probes = np.arange(n)%c
    outside = scores.T[np.arange(c)[:,None]!=probes].reshape(c,-1)
    # Four effective exceedances of shrinkage toward the pooled training tail.
    center = outside.mean(1)
    scale = np.sqrt((outside.var(1)+outside.var())/2)
    u = np.quantile(outside,.8,axis=1)
    excess = np.maximum(outside-u[:,None],0.)
    counts = (excess>0).sum(1)
    pooled = excess.sum()/max(1,counts.sum())
    beta = (excess.sum(1)+4*pooled)/(counts+4)
    return np.stack((center,np.maximum(scale,1e-6),u,np.maximum(beta,1e-6)))


def represent(scores,stats):
    center,sd,u,beta = stats
    t = (scores-u)/beta
    return np.column_stack((mixture(scores),mixture((scores-center)/sd),
                            t.max(1),mixture(t)))


def rank(known,obs):
    # Larger scores indicate stronger membership. Count ties in favor of the known side.
    return (1+np.searchsorted(np.sort(known),obs,side='right'))/(len(known)+1)


class Tail:
    def __init__(self,x,stats,cal,cuts,params):
        self.x,self.stats,self.cal,self.cuts,self.params = x,stats,cal,cuts,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,23,320) or not len(batch):
            raise ValueError('Expected C x 5 x 23 x 320 current observations')
        if previous is None:
            if params is None or len(batch)<3:
                raise ValueError('Missing source or negative devices')
            x = batch.copy()
        else:
            if params is not None:
                raise ValueError('No source changes during registration')
            params = previous.params
            x = np.concatenate([previous.x,batch])
        stats,cal = [],[]
        for i in range(5):
            train = np.delete(x,i,axis=1)
            inner = np.concatenate([affinity(train[:,j],np.delete(train,j,axis=1),params)
                                    for j in range(4)])
            stat = tail_fit(inner)
            stats.append(stat)
            cal.append(represent(affinity(x[:,i],train,params),stat))
        cuts = np.quantile(np.concatenate(cal),.05,axis=0)
        return cls(x,np.stack(stats),np.stack(cal),cuts,params)

    def scores(self,q):
        # The support set is the sole state. New enrollment cannot turn old refusals
        # into a permanent veto on a later device.
        full = affinity(q,self.x,self.params)
        per = np.stack([represent(affinity(q,np.delete(self.x,i,axis=1),self.params),s)
                        for i,s in enumerate(self.stats)])
        avg = per.mean(0)
        global_p = rank(self.cal[:,:,3].ravel(),avg[:,3])
        split_p = np.median([rank(y[:,3],x[:,3]) for x,y in zip(per,self.cal)],axis=0)
        # Union approximation for the exponential tail at the maximum.
        limit = np.log(.2*len(self.x)/.10)
        return np.column_stack((mixture(full)-self.cuts[0],avg-self.cuts,
                                avg[:,2]-limit,global_p-.10,split_p-.10)),np.column_stack((avg,global_p,split_p,full))

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Candidate not in gallery')
        scores,h = self.scores(feature[None])
        margin = float(scores[0,ARMS.index(arm)])
        return dict(candidate=int(candidate),accepted=margin>=0,margin=margin,version=VERSION,
                    evidence=h[0].tolist(),pooled_rank=float(h[0,4]),split_rank=float(h[0,5]))

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,stats=self.stats,cal=self.cal,cuts=self.cuts,
                     **self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if (str(f['version'])!=VERSION or f['stats'].shape!=(5,4,len(f['support']))
                    or f['cal'].shape!=(5,len(f['support']),4)):
                raise ValueError('Wrong local tail state')
            return cls(f['support'],f['stats'],f['cal'],f['cuts'],
                       {k:f[k] for k in f.files if k not in {'support','stats','cal','version','cuts'}})

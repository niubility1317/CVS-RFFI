"""Support-fitted verification after a proxy nomination, retaining alternative-template evidence."""
import numpy as np
from . import named_support as prior,partial_identity as partial,band_span as band
from .named_support import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-proxy-1'
ARMS=(*prior.ARMS[:5],'named_plus','proxy_single','proxy_pair')
PRIMARY='proxy_pair'


def rivals(v):
    if v.ndim!=2 or v.shape[1]<2 or not np.isfinite(v).all():
        raise ValueError('Invalid candidate field')
    rows=np.arange(len(v))
    winner=v.argmax(1)
    masked=v.copy()
    masked[rows,winner]=-np.inf
    out=np.broadcast_to(v.max(1)[:,None],v.shape).copy()
    out[rows,winner]=masked.max(1)
    return out


def episodes(K):
    """The nomination proxy never looks at the identities of held probes."""
    if K.ndim!=3 or K.shape[0]!=2 or K.shape[1]!=K.shape[2] or K.shape[1]%5 or K.shape[1]<20:
        raise ValueError('Need two matched five-shot support kernels')
    ix=np.arange(K.shape[1]).reshape(-1,5)
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(len(ix)):
            keep=np.arange(len(ix))!=i
            s=train[keep].ravel()
            z=partial.responses(band.fit(K[:,s][:,:,s],4),K[:,probes][:,:,s],K[:,probes,probes])
            pick=z[:,1].argmax(1)
            v=z.mean(1)
            rows=np.arange(len(pick))
            obs=np.column_stack((v[rows,pick],rivals(v)[rows,pick]))
            yield obs[keep],obs[i],np.flatnonzero(keep)[pick[keep]]==rows[keep]


def common_covariance(a,b,n):
    pos,neg=a.mean(0),b.mean(0)
    p=a-pos
    q=b-neg
    cov=(p.T@p/len(p)+q.T@q/len(q))/2.
    cov+=np.eye(2)*max(np.trace(cov)/(2.*(n-1)),1.e-12)
    return cov


def fit(a,b,n):
    cov=common_covariance(a,b,n)
    pos,neg=a.mean(0),b.mean(0)
    diff=pos-neg
    slope=np.stack(([diff[0]/cov[0,0],0.],np.linalg.solve(cov,diff)))
    return np.column_stack((slope,-.5*slope@(pos+neg)))


def calibration(K):
    positives,negatives,hits=zip(*episodes(K))
    a,b,correct=np.concatenate(positives),np.stack(negatives),np.concatenate(hits)
    return fit(a,b,K.shape[1]//5),np.array([len(correct),correct.sum(),len(b)],dtype=np.int64)


def rules(params,n):
    return params[f'partial_{n}'],params[f'proxy_{n}']


def all_claims(base,z,rule):
    old,model=rule
    control=prior.all_claims(base,z,old)[:,:,1]
    v=z.mean(1)
    features=np.stack((v,rivals(v)),axis=2)
    llr=features@model[:,:2].T+model[:,2]
    return np.concatenate((control[:,:,None],base[:,None,None]+np.tanh(.5*llr)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Proxy(prior.Named):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        state.fit_nomination()
        return state

    def fit_nomination(self):
        n=len(self.x)
        self.params[f'proxy_{n}'],self.params[f'count_{n}']=calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for prefix,shape in [('proxy',(2,3)),('count',(3,))]:
                    key=f'{prefix}_{n}'
                    v=f[key]
                    if v.shape!=shape or not np.isfinite(v).all():
                        raise ValueError('Invalid nomination calibration')
                    state.params[key]=v
        return state


class Membership(prior.Membership):
    version,backend=VERSION,Proxy
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4))


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

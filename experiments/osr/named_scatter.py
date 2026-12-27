"""Candidate verification from support-only low-rank Gaussian densities in two kernels."""
from functools import cached_property
import numpy as np

from . import named_proxy as proxy,named_support as prior,partial_identity as partial,band_span as band
from .cohort_offset import Offset
from .named_support import DEPTH,SPACE,encode,extract

VERSION='osr-named-scatter-1'
ARMS=(*prior.ARMS[:5],'proxy_pair','spherical_pair','scatter_pair')
PRIMARY='scatter_pair'


class ScatterDensity:
    """The isotropic and low-rank models use exactly the same means and noise scale."""
    def __init__(self,K,k):
        n=len(K)//k
        if k<2 or n<2 or K.shape!=(n*k,n*k) or not np.isfinite(K).all():
            raise ValueError('Invalid support kernel')
        self.k=k
        self.center=K.mean(0)
        self.level=K.mean()
        G=K-self.center-self.center[:,None]+self.level
        rows=np.arange(n)
        blocks=G.reshape(n,k,n,k)[rows,:,rows,:]
        self.avg=blocks.mean(1)
        self.norm=self.avg.mean(1)
        self.R=(np.eye(k)-1./k)/np.sqrt(k-1)
        D=self.R@blocks@self.R
        self.noise=max(np.trace(D,axis1=1,axis2=2).mean()/(k-1),1.e-10)
        A=np.eye(k)+D/self.noise
        sign,self.logdet=np.linalg.slogdet(A)
        if (sign<=0).any():
            raise ValueError('Invalid scatter covariance')
        self.inv=np.linalg.inv(A)/self.noise

    def scores(self,cross):
        # The common isotropic background cancels the query's squared norm.
        centered=cross-cross.mean(1,keepdims=True)-self.center+self.level
        blocks=centered.reshape(len(cross),-1,self.k)
        isotropic=(2.*blocks.mean(2)-self.norm)/(2.*self.noise)
        w=(blocks-self.avg)@self.R
        gain=np.einsum('qni,nij,qnj->qn',w,self.inv,w)
        return np.stack((isotropic,isotropic+.5*(gain/self.noise-self.logdet)),axis=1)


def paired(channels):
    return np.stack([np.stack((v,proxy.rivals(v)),axis=2) for v in channels.transpose(1,0,2)],axis=2)


def fields(models,cross):
    return np.mean([m.scores(c) for m,c in zip(models,cross,strict=True)],axis=0)


def calibrate(K):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative,hits=[],[],0
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            keep=np.arange(n)!=i
            s=train[keep].ravel()
            bank=K[:,s][:,:,s]
            cross=K[:,probes][:,:,s]
            z=partial.responses(band.fit(bank,4),cross,K[:,probes,probes])
            pick=z[:,1].argmax(1)
            match=fields([ScatterDensity(a,4) for a in bank],cross)
            obs=paired(np.concatenate((z.mean(1,keepdims=True),match),axis=1))[np.arange(n),pick]
            positive.append(obs[keep])
            negative.append(obs[i])
            hits+=np.sum(np.flatnonzero(keep)[pick[keep]]==np.flatnonzero(keep))
    a,b=np.concatenate(positive),np.stack(negative)
    model=np.stack([proxy.fit(a[:,i],b[:,i],n) for i in range(3)])
    return model[0],np.array([len(a),hits,len(b)]),model[1:,1]


def rules(params,n):
    return proxy.rules(params,n),params[f'scatter_{n}']


def all_claims(base,z,rule):
    if z.ndim!=3 or z.shape[1]!=4 or not np.isfinite(z).all():
        raise ValueError('Missing per-packet scatter response')
    old,model=rule
    control=proxy.all_claims(base,z[:,:2],old)[:,:,2]
    llr=(paired(z[:,2:])*model[:,:2]).sum(-1)+model[:,2]
    return np.concatenate((control[:,:,None],base[:,None,None]+np.tanh(.5*llr)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Scatter(proxy.Proxy):
    version=VERSION

    @cached_property
    def densities(self):
        return [ScatterDensity(K,5) for K in self.gram]

    def fit_nomination(self):
        n=len(self.x)
        model,count,scatter=calibrate(self.gram)
        self.params.update({f'proxy_{n}':model,f'count_{n}':count,f'scatter_{n}':scatter})

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        cross,diag=self.kernel(q,self.bank)
        z=partial.responses(self.models,cross,diag)
        return self.combine(history,h,z),h,w,np.concatenate((z,fields(self.densities,cross)),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                key=f'scatter_{n}'
                v=f[key]
                if v.shape!=(2,3) or not np.isfinite(v).all():
                    raise ValueError('Invalid scatter state')
                state.params[key]=v
        return state


class Membership(proxy.Membership):
    version,backend=VERSION,Scatter
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4))


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

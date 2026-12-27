"""Match six responses to one nominated TX and one shared competitor."""
import numpy as np

from . import named_proxy as proxy,named_support as prior,partial_identity as partial,band_span as band
from . import six_response as six
from .six_response import DEPTH,SPACE,encode,extract
from .cohort_offset import Offset
from .support_alignment import cached_replay

VERSION='osr-named-views-1'
ARMS=(*prior.ARMS[:5],'proxy_pair','six_pair','joint_pair')
PRIMARY='joint_pair'


def pairs(z):
    if z.ndim!=3 or z.shape[1]!=6 or z.shape[2]<2 or not np.isfinite(z).all():
        raise ValueError('Expected six registered response fields')
    v=z.mean(1)
    r=proxy.rivals(v)
    # In a tie average only the co-leading rivals, excluding the claim itself.
    select=(r[:,:,None]==v[:,None,:])&~np.eye(v.shape[1],dtype=bool)
    weights=select/select.sum(2,keepdims=True)
    xs=z.transpose(0,2,1)
    return np.stack((v,r),axis=2),np.concatenate((xs,weights@xs),axis=2)


def covariance(a,b,n):
    """OAS shrinkage with distinct enrolled devices as the effective count."""
    p,q=a-a.mean(0),b-b.mean(0)
    S=.5*(p.T@p/len(p)+q.T@q/len(q))
    d=len(S)
    tr=np.trace(S)
    sq=(S*S).sum()
    denom=(n+1.-2./d)*(sq-tr**2/d)
    alpha=min(1.,((1.-2./d)*sq+tr**2)/denom) if denom>0 else 1.
    cov=(1.-alpha)*S+alpha*max(tr/d,1.e-12)*np.eye(d)
    return cov,alpha


def fit_views(a,b,n):
    cov,alpha=covariance(a,b,n)
    diff=a.mean(0)-b.mean(0)
    w=np.linalg.solve(cov,diff)
    return np.r_[w,-.5*w@(a.mean(0)+b.mean(0)),alpha]


def calibration(K):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative,hits=[],[],0
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        for i in range(n):
            keep=np.arange(n)!=i
            s=train[keep].ravel()
            z=partial.responses(band.fit(K[:,s][:,:,s],4),K[:,probes][:,:,s],K[:,probes,probes])
            pick=z[:,1].argmax(1)
            v=z[:,:2].mean(1)
            old=np.stack((v,proxy.rivals(v)),axis=2)
            obs=np.concatenate((old,*pairs(z)),axis=2)[np.arange(n),pick]
            positive.append(obs[keep])
            negative.append(obs[i])
            hits+=np.sum(np.flatnonzero(keep)[pick[keep]]==np.flatnonzero(keep))
    a,b=np.concatenate(positive),np.stack(negative)
    return (proxy.fit(a[:,:2],b[:,:2],n),np.array([len(a),hits,len(b)]),
            proxy.fit(a[:,2:4],b[:,2:4],n)[1],fit_views(a[:,4:],b[:,4:],n))


def rules(params,n):
    return proxy.rules(params,n),params[f'six_{n}'],params[f'joint_{n}']


def all_claims(base,z,rule):
    old,model,joint=rule
    mean,full=pairs(z)
    control=proxy.all_claims(base,z[:,:2],old)[:,:,2]
    llr=np.stack((mean@model[:2]+model[2],full@joint[:12]+joint[12]),axis=2)
    return np.concatenate((control[:,:,None],base[:,None,None]+np.tanh(.5*llr)),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Views(proxy.Proxy):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(six.grams)

    def calibrate(self):
        return partial.calibration(self.gram[:2])

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),calibration(self.gram),strict=True):
            self.params[f'{prefix}_{n}']=item

    def combine(self,history,h,z):
        return super().combine(history,h,z[:,:2])

    def full(self,q):
        history,h,w=Offset.trace(self,q)
        z=partial.responses(self.models,*self.kernel(q,self.bank))
        return self.combine(history,h,z),h,w,z

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for prefix,shape in [('six',(3,)),('joint',(14,))]:
                    key=f'{prefix}_{n}'
                    v=f[key]
                    if v.shape!=shape or not np.isfinite(v).all():
                        raise ValueError('Invalid six-view calibration')
                    state.params[key]=v
        return state


class Membership(proxy.Membership):
    version,backend,space,depth=VERSION,Views,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

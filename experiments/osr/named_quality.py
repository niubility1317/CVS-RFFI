"""Within-device effects of packet-local repetition quality on the R99 verification likelihood."""
import numpy as np

from . import named_pool as pool,named_views as views,named_support as prior,six_response as six
from .named_dc import spectra
from .six_response import encode

VERSION='osr-named-quality-1'
SPACE=six.SPACE+'-stf-quality-1'
DEPTH=six.DEPTH+1
ARMS=(*prior.ARMS[:5],'linear_link','quality_location','quality_roles')
PRIMARY='quality_roles'


def measure(raw):
    # The seven equal-length received periods are already aligned for packet-local frequency offset.
    y=spectra(raw,24)
    energy=(abs(y)**2).sum((1,2))
    if (energy<=0.).any():
        raise ValueError('No usable short training field')
    error=(abs(y-y.mean(1,keepdims=True))**2).sum((1,2))
    return np.log(error/energy+1.e-8)


def extract(raw,restored,encoder):
    core=six.extract(raw,restored,encoder)
    extra=np.zeros((len(raw),1,320),dtype='f')
    extra[:,0,0]=measure(raw)
    return np.concatenate((core,extra),axis=1)


def original(q,bank):
    x=q[:,:six.DEPTH]
    return six.grams(x,x if q is bank else bank[:,:six.DEPTH])


def within(x,quality):
    """One response per physical probe. Eliminate device means before regressing."""
    u=quality-quality.mean(1,keepdims=True)
    v=x-x.mean(1,keepdims=True)
    ss=(u*u).sum()
    return (u[:,:,None]*v).sum((0,1))/ss if ss>1.e-12 else np.zeros(x.shape[2])


def coefficients(a,b,qa,qb,t):
    n=len(t)
    cov,alpha=views.covariance(a,b,n)
    pos=(1.-alpha)*within(qa,t)
    neg=(1.-alpha)*within(qb,t)
    common=.5*(pos+neg)
    w=np.linalg.solve(cov,a.mean(0)-b.mean(0))
    delta=np.linalg.solve(cov,pos-neg)
    center=.5*(a.mean(0)+b.mean(0))
    return np.r_[delta,-center@delta,-common@delta,-common@w]


def calibration(K,t):
    n=len(t)
    positive,negative=[],[]
    qa=np.zeros((n,5,12))
    qb=np.zeros_like(qa)
    for j,(keep,i,z) in enumerate(pool.episodes(K)):
        x=views.pairs(z)[1][np.arange(n),z[:,1].argmax(1)]
        positive.append(x[keep])
        negative.append(x[i])
        # In each position fold the same probe is positive under n-1 masks and negative once.
        qa[keep,j//n]+=x[keep]/(n-1)
        qb[i,j//n]=x[i]
    return coefficients(np.concatenate(positive),np.stack(negative),qa,qb,t)


def rules(params,n):
    return params[f'joint_{n}'],params[f'quality_{n}'],params[f'levels_{n}']


def all_claims(base,z,rule):
    if z.ndim!=3 or z.shape[1]!=7 or not np.isfinite(z).all() or not np.all(z[:,6]==z[:,6,:1]):
        raise ValueError('One quality value per packet required')
    joint,coef,levels=rule
    x=views.pairs(z[:,:6])[1]
    u=np.clip(z[:,6,:1],levels[1],levels[2])-levels[0]
    linear=x@joint[:12]+joint[12]
    shift=linear+coef[14]*u
    conditional=shift+u*(x@coef[:12]+coef[12]+coef[13]*u)
    return base[:,None,None]+.5*np.stack((linear,shift,conditional),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Quality(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(original)

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        t=self.x[:,:,-1,0].astype(float)
        self.params[f'quality_{n}']=calibration(self.gram,t)
        self.params[f'levels_{n}']=np.r_[t.mean(),t.min(),t.max(),np.quantile(t,[.25,.5,.75])]

    def full(self,q):
        s,h,w,z=super().full(q)
        t=np.broadcast_to(q[:,-1:,0,None],(len(q),1,len(self.x)))
        return s,h,w,np.concatenate((z,t),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('quality',15),('levels',6)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid packet quality model')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Quality,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

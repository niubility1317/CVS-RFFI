"""Center-bin power and carrier-referenced phase closure on the received WiSig preamble."""
import numpy as np

from . import named_pool as pool,named_support as prior,named_views as views,six_response as six
from .six_response import encode

VERSION='osr-named-dc-1'
SPACE=six.SPACE+'-stf-dc-1'
DEPTH=six.DEPTH+2
ARMS=(*prior.ARMS[:5],'linear_link','dc_power','dc_closure')
PRIMARY='dc_closure'
ACTIVE=np.r_[-6:0,1:7]
LEFT,RIGHT=np.array([(a,b) for a in ACTIVE for b in ACTIVE if a<=b and a+b in ACTIVE]).T
WIDTH=1+2*len(LEFT)


def spectra(iq,delay):
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or not np.isfinite(iq).all():
        raise ValueError('Expected a finite received WiSig packet')
    z=iq[:,0].astype(float)+1j*iq[:,1]
    cycles=z[:,40+delay:180+delay].reshape(-1,7,20)
    step=np.angle((cycles[:,1:]*cycles[:,:-1].conj()).sum((1,2)))
    index=np.arange(140).reshape(7,20)
    y=cycles*np.exp(-1j*step[:,None,None]*index/20.)
    return np.fft.fft(y,axis=2)/20.


def describe(Y):
    avg=Y.mean(1)
    noise=(np.abs(Y-avg[:,None])**2).mean(1)/(Y.shape[1]-1)
    power=abs(avg)**2
    ref=power[:,ACTIVE].mean(1,keepdims=True)
    if (ref<=1.e-16).any() or not np.isfinite(ref).all():
        raise ValueError('No occupied training tones')
    level=power+noise+1.e-8*ref
    unit=avg/np.sqrt(level)
    c=unit[:,0:1]*unit[:,LEFT+RIGHT]*np.conj(unit[:,LEFT]*unit[:,RIGHT])
    return np.column_stack((level[:,0:1]/ref,c.real,c.imag))


def extract(raw,restored,encoder):
    core=six.extract(raw,restored,encoder)
    extra=np.stack([describe(spectra(v,delay)) for v,delay in ((raw,24),(restored,0))],axis=1)
    return np.concatenate((core,np.pad(extra,((0,0),(0,0),(0,320-WIDTH))).astype('f')),axis=1)


def dc_grams(q,bank):
    a=q[:,-2:,:WIDTH].astype(float)
    b=a if q is bank else bank[:,-2:,:WIDTH].astype(float)
    if (a[:,:,0]<=0).any() or (b[:,:,0]<=0).any():
        raise ValueError('Nonpositive relative power')
    s,t=a[:,:,0],b[:,:,0]
    energy=(2.*np.sqrt(s[:,None]*t)/(s[:,None]+t)).mean(2)
    x=a[:,:,1:].reshape(len(q),-1)/np.sqrt(2*len(LEFT))
    y=b[:,:,1:].reshape(len(bank),-1)/np.sqrt(2*len(LEFT))
    return np.stack((energy,x@y.T)),np.stack((np.ones(len(x)),(x*x).sum(1)))


def grams(q,bank):
    a=q[:,:six.DEPTH]
    primary=six.grams(a,a if q is bank else bank[:,:six.DEPTH])
    return tuple(np.concatenate((p,d)) for p,d in zip(primary,dc_grams(q,bank),strict=True))


def observations(z):
    if z.ndim!=3 or z.shape[1]!=8 or not np.isfinite(z).all():
        raise ValueError('Eight registered fields required')
    pair,x=views.pairs(z[:,:6])
    select=(z[:,:6].mean(1)[:,None,:]==pair[:,:,1:2])&~np.eye(z.shape[2],dtype=bool)
    weights=select/select.sum(2,keepdims=True)
    y=z[:,6:].transpose(0,2,1)
    additions=np.stack((y,weights@y),axis=3).reshape(len(z),z.shape[2],4)
    return np.concatenate((x,additions),axis=2)


def calibration(K):
    positive,negative=[],[]
    for keep,i,z in pool.episodes(K):
        x=observations(z)[np.arange(len(z)),z[:,1].argmax(1)]
        positive.append(x[keep])
        negative.append(x[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return views.fit_views(a[:,:14],b[:,:14],K.shape[1]//5),views.fit_views(a,b,K.shape[1]//5)


def rules(params,n):
    return params[f'joint_{n}'],params[f'dc_power_{n}'],params[f'dc_closure_{n}']


def all_claims(base,z,rule):
    x=observations(z)
    values=[x[:,:,:d]@w[:d]+w[d] for w,d in zip(rule,(12,14,16),strict=True)]
    return base[:,None,None]+.5*np.stack(values,axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Center(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'dc_power_{n}'],self.params[f'dc_closure_{n}']=calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('dc_power',16),('dc_closure',18)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid DC calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Center,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

"""Test fixed-offset suppression against the unchanged within-packet DC evidence."""
import numpy as np

from . import named_dc as dc,named_pool as pool,named_support as prior,named_views as views
from .six_response import encode

VERSION='osr-named-dc-split-1'
SPACE=dc.SPACE+'-split-1'
DEPTH=dc.DEPTH+2
ARMS=(*dc.ARMS[:6],'dc_closure','dc_split')
PRIMARY='dc_split'


def separate(iq,delay):
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or not np.isfinite(iq).all():
        raise ValueError('Expected a finite received WiSig packet')
    z=iq[:,0].astype(float)+1j*iq[:,1]
    y=z[:,40+delay:180+delay].reshape(-1,7,20)
    # A constant additive offset cancels from this frequency estimate.
    centered=y-y.mean(2,keepdims=True)
    step=np.angle((centered[:,1:]*centered[:,:-1].conj()).sum((1,2)))
    u=np.exp(1j*step[:,None]*np.arange(7))
    p=1.-u*u.conj().mean(1,keepdims=True)
    norm=(abs(p)**2).sum(1)
    residual=y-u[:,:,None]*(u[:,:,None].conj()*y).mean(1,keepdims=True)
    numerator=(p[:,:,None].conj()*residual).sum((1,2))
    info=20.*norm
    valid=norm>7.*np.finfo(float).eps
    ls=np.divide(numerator,info,out=np.zeros_like(numerator),where=valid)
    error=residual-p[:,:,None]*ls[:,None,None]
    sigma2=(abs(error)**2).sum((1,2))/(120-valid.astype(int))
    # Keep the DC scale local to this packet. At zero rotation the two modes coincide.
    scale=(abs(y.mean(2))**2).mean(1)
    denom=info*scale+sigma2
    weight=np.divide(info*scale,denom,out=np.zeros_like(scale),where=valid&(denom>0.))
    offset=weight*ls
    rotation=np.exp(-1j*step[:,None,None]*np.arange(140).reshape(7,20)/20.)
    spec=np.fft.fft((y-offset[:,None,None])*rotation,axis=2)/20.
    features=dc.describe(spec)
    energy=(abs(y)**2).mean((1,2))
    return np.column_stack((features,norm/7.,weight,abs(offset)**2/energy,step))


def extract(raw,restored,encoder):
    core=dc.extract(raw,restored,encoder)
    extra=np.stack((separate(raw,24),separate(restored,0)),axis=1)
    return np.concatenate((core,np.pad(extra,((0,0),(0,0),(0,320-extra.shape[-1]))).astype('f')),axis=1)


def grams(q,bank):
    first=q[:,:dc.DEPTH]
    baseline=dc.grams(first,first if q is bank else bank[:,:dc.DEPTH])
    return tuple(np.concatenate((a,b)) for a,b in zip(baseline,dc.dc_grams(q,bank),strict=True))


def observations(z):
    if z.ndim!=3 or z.shape[1]!=10 or not np.isfinite(z).all():
        raise ValueError('Expected six core and two pairs of DC fields')
    return dc.observations(z[:,:8]),dc.observations(z[:,[0,1,2,3,4,5,8,9]])


def calibration(K):
    positive,negative=[],[]
    for keep,i,z in pool.episodes(K):
        x=np.stack(observations(z),axis=2)[np.arange(len(z)),z[:,1].argmax(1)]
        positive.append(x[keep])
        negative.append(x[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return [views.fit_views(a[:,j],b[:,j],K.shape[1]//5) for j in range(2)]


def rules(params,n):
    return params[f'joint_{n}'],params[f'dc_closure_{n}'],params[f'dc_split_{n}']


def all_claims(base,z,rule):
    original,split=observations(z)
    values=[x@w[:-2]+w[-2] for x,w in zip((original[:,:,:12],original,split),rule,strict=True)]
    return base[:,None,None]+.5*np.stack(values,axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Split(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'dc_closure_{n}'],self.params[f'dc_split_{n}']=calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name in ARMS[-2:]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(18,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid DC calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Split,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

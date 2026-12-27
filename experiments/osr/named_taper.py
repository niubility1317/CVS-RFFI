"""Recover signed STF/LTF transition coefficients through a same-packet FIR model."""
import numpy as np

from . import named_boundary as edge,named_support as prior,named_views as views,six_response as six
from .six_response import encode
from .named_hull import all_claims,recompute

VERSION='osr-named-taper-1'
SPACE=six.SPACE+'-taper-direction-1'
DEPTH=six.DEPTH+2
ARMS=(*prior.ARMS[:5],'linear_link','taper_magnitude','taper_signed')
PRIMARY='taper_signed'
DELTA=edge.tx.ideal(edge.EDGE,True)-edge.tx.ideal(edge.EDGE,False)
LAG=edge.EDGE[:,None]-edge.EDGE
WIDTH=2*len(DELTA)


def directions(train,residual,noise):
    # The unknown perturbation at j acts on (long-short)[j] before the estimated FIR.
    taps=train@edge.INVERSE.T
    fir=np.pad(taps,((0,0),(5,5)))[:,LAG+10]
    D=fir*DELTA
    adj=D.conj().transpose(0,2,1)
    normal=adj@D
    ridge=normal.trace(axis1=1,axis2=2).real/len(DELTA)
    decoder=np.linalg.solve(normal+np.maximum(ridge,1.e-12)[:,None,None]*np.eye(len(DELTA)),adj)
    c=(decoder@residual[:,:,None])[:,:,0]
    # With noise of unit variance on the fit and held window, cov(e) = I + P P^H.
    var=(abs(decoder)**2).sum((1,2))+(abs(decoder@edge.PREDICT)**2).sum((1,2))
    return c/np.sqrt((abs(c)**2).sum(1)+noise*var+1.e-10)[:,None]


def describe(iq,delay):
    train,measured,noise=edge.observe(iq,delay)
    c=directions(train,measured-train@edge.PREDICT.T,noise)
    return np.column_stack((c.real,c.imag))


def extract(raw,restored,encoder):
    core=six.extract(raw,restored,encoder)
    extra=np.stack([describe(iq,d) for iq,d in ((raw,24),(restored,0))],axis=1)
    return np.concatenate((core,np.pad(extra,((0,0),(0,0),(0,320-WIDTH))).astype('f')),axis=1)


def descriptors(x):
    u=x[:,-2:,:WIDTH].astype(float).reshape(len(x),2,2,-1)
    r=u[:,:,0]+1j*u[:,:,1]
    return [v.reshape(len(x),-1)/np.sqrt(2.) for v in (abs(r),u)]


def grams(q,bank):
    x=q[:,:six.DEPTH]
    primary=six.grams(x,x if q is bank else bank[:,:six.DEPTH])
    a=descriptors(q)
    b=a if q is bank else descriptors(bank)
    gram=np.stack([u@v.T for u,v in zip(a,b,strict=True)])
    diag=np.stack([(u*u).sum(1) for u in a])
    return np.concatenate((primary[0],gram)),np.concatenate((primary[1],diag))


def rules(params,n):
    return params[f'joint_{n}'],params[f'taper_magnitude_{n}'],params[f'taper_signed_{n}']


class Taper(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'taper_magnitude_{n}'],self.params[f'taper_signed_{n}']=edge.calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('taper_magnitude',16),('taper_signed',16)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid taper calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Taper,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

"""Compare a held STF/LTF transition with its same-packet linear prediction."""
import numpy as np

from . import named_pool as pool,named_support as prior,named_views as views,six_response as six
from . import tangent as tx
from .six_response import encode
from .named_dc import observations
from .named_hull import all_claims,recompute

VERSION='osr-named-boundary-1'
SPACE=six.SPACE+'-stf-ltf-transition-1'
DEPTH=six.DEPTH+2
ARMS=(*prior.ARMS[:5],'linear_link','window_match','edge_match')
PRIMARY='edge_match'
EDGE=np.arange(195,206)
TIMES=EDGE[:,None]-tx.LAGS
DESIGN=np.where(TIMES<200,tx.ideal(TIMES,False),tx.ideal(TIMES,True))
# The 20 short-field samples each average seven repeats. No boundary sample enters the fit.
WEIGHT=np.sqrt(np.r_[np.full(20,7.),np.ones(len(tx.TAIL))])
TRAIN=tx.X*WEIGHT[:,None]
INVERSE=np.linalg.pinv(TRAIN)
PROJECT=TRAIN@INVERSE
PREDICT=DESIGN@INVERSE
DOF=len(TRAIN)-TRAIN.shape[1]
UNCERTAINTY=len(EDGE)+np.linalg.norm(PREDICT)**2
WIDTH=4*len(EDGE)


def observe(iq,delay):
    if iq.ndim!=3 or iq.shape[1:]!=(2,256) or delay not in (0,24) or not np.isfinite(iq).all():
        raise ValueError('Expected one finite WiSig observation with a known alignment')
    z=iq[:,0].astype(float)+1j*iq[:,1]
    cycles=z[:,40+delay:180+delay].reshape(-1,7,20)
    scale=np.sqrt((abs(cycles)**2).mean((1,2)))
    if np.any(scale<1.e-9):
        raise ValueError('Empty short field')
    omega=np.angle((cycles[:,1:]*cycles[:,:-1].conj()).sum((1,2)))/20.
    y=z*np.exp(-1j*omega[:,None]*np.arange(256))/scale[:,None]
    short=y[:,40+delay:180+delay].reshape(-1,7,20).mean(1)
    train=np.column_stack((short,y[:,tx.TAIL+delay]))*WEIGHT
    fit=train@PROJECT.T
    noise=(abs(train-fit)**2).sum(1)/DOF
    return train,y[:,EDGE+delay],noise


def describe(iq,delay):
    train,edge,noise=observe(iq,delay)
    v=np.stack((edge,edge-train@PREDICT.T),axis=1)
    v/=np.sqrt((abs(v)**2).sum(2)+noise[:,None]*UNCERTAINTY+1.e-10)[:,:,None]
    return np.stack((v.real,v.imag),axis=2).reshape(len(iq),WIDTH)


def extract(raw,restored,encoder):
    core=six.extract(raw,restored,encoder)
    extra=np.stack([describe(iq,d) for iq,d in ((raw,24),(restored,0))],axis=1)
    return np.concatenate((core,np.pad(extra,((0,0),(0,0),(0,320-WIDTH))).astype('f')),axis=1)


def edge_grams(q,bank):
    def read(x):
        r=x[:,-2:,:WIDTH].astype(float).reshape(len(x),2,2,2,len(EDGE))
        return (r[:,:,:,0]+1j*r[:,:,:,1]).transpose(2,1,0,3)
    a=read(q)
    b=a if q is bank else read(bank)
    cross=(abs(a@b.conj().swapaxes(-1,-2))**2).mean(1)
    diag=(((abs(a)**2).sum(3))**2).mean(1)
    return cross,diag


def grams(q,bank):
    a=q[:,:six.DEPTH]
    primary=six.grams(a,a if q is bank else bank[:,:six.DEPTH])
    return tuple(np.concatenate((p,d)) for p,d in zip(primary,edge_grams(q,bank),strict=True))


def calibration(K):
    positive,negative=[],[]
    for keep,i,z in pool.episodes(K):
        x=observations(z)[np.arange(len(z)),z[:,1].argmax(1)]
        positive.append(x[keep])
        negative.append(x[i])
    a,b=np.concatenate(positive),np.stack(negative)
    return [views.fit_views(a[:,j],b[:,j],K.shape[1]//5) for j in (np.arange(14),np.r_[:12,14:16])]


def rules(params,n):
    return params[f'joint_{n}'],params[f'window_match_{n}'],params[f'edge_match_{n}']


class Boundary(views.Views):
    version,depth=VERSION,DEPTH
    kernel=staticmethod(grams)

    def fit_nomination(self):
        n=len(self.x)
        for prefix,item in zip(('proxy','count','six','joint'),views.calibration(self.gram[:6]),strict=True):
            self.params[f'{prefix}_{n}']=item
        self.params[f'window_match_{n}'],self.params[f'edge_match_{n}']=calibration(self.gram)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for name,size in [('window_match',16),('edge_match',16)]:
                    key=f'{name}_{n}'
                    if f[key].shape!=(size,) or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid transition calibration')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend,space,depth=VERSION,Boundary,SPACE,DEPTH
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

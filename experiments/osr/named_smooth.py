"""Nonlinear candidate verification using only the twelve pre-fusion R99 coordinates."""
import numpy as np
from scipy.special import logsumexp
from scipy.spatial.distance import cdist

from . import named_pool as pool,named_support as prior,named_views as views
from .named_views import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-smooth-1'
ARMS=(*prior.ARMS[:5],'linear_link','shared_smooth','class_smooth')
PRIMARY='class_smooth'


def fit_kernels(a,b,n):
    cov,_=views.covariance(a,b,n)
    white=np.linalg.inv(np.linalg.cholesky(cov)).T
    means=np.stack((a.mean(0),b.mean(0)))
    return white,means,(a-means[0])@white,(b-means[1])@white


def calibration(K):
    positive,negative=[],[]
    for keep,i,z in pool.episodes(K):
        x=views.pairs(z)[1][np.arange(len(z)),z[:,1].argmax(1)]
        positive.append(x[keep])
        negative.append(x[i])
    return fit_kernels(np.concatenate(positive),np.stack(negative),K.shape[1]//5)


def log_mixtures(x,params,h):
    """Class-balanced shared shape and separate shapes with the same smoothing scale."""
    white,means,a,b=params
    if x.ndim!=2 or x.shape[1]!=12 or not 0.<h<=1. or not np.isfinite(x).all():
        raise ValueError('Invalid probe or bandwidth')
    centers=[np.sqrt(1.-h*h)*v for v in (a,b)]
    outputs=[]
    for start in range(0,len(x),256):
        likelihood=[]
        for j in range(2):
            probe=(x[start:start+256]-means[j])@white
            terms=[]
            for bank in centers:
                sq=cdist(probe,bank,'sqeuclidean')
                terms.append(logsumexp(sq*(-.5/h**2),axis=1)-np.log(len(bank)))
            likelihood.append(np.stack((np.logaddexp(*terms)-np.log(2.),terms[j]),axis=1))
        outputs.append(likelihood[0]-likelihood[1])
    return np.concatenate(outputs)


def rules(params,n):
    return params[f'joint_{n}'],tuple(params[f'smooth_{k}_{n}'] for k in range(4))


def all_claims(base,z,rule):
    joint,kernels=rule
    x=views.pairs(z)[1]
    n=z.shape[2]
    llr=log_mixtures(x.reshape(-1,12),kernels,n**(-1./16)).reshape(len(z),n,2)
    linear=x@joint[:12]+joint[12]
    return base[:,None,None]+.5*np.concatenate((linear[:,:,None],llr),axis=2)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Smooth(views.Views):
    version=VERSION

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        for k,v in enumerate(calibration(self.gram)):
            self.params[f'smooth_{k}_{n}']=v

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                for k,shape in enumerate(((12,12),(2,12),(5*n*(n-1),12),(5*n,12))):
                    key=f'smooth_{k}_{n}'
                    if f[key].shape!=shape or not np.isfinite(f[key]).all():
                        raise ValueError('Invalid kernel mixture state')
                    state.params[key]=f[key]
        return state


class Membership(views.Membership):
    version,backend=VERSION,Smooth
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

"""Keep old and incoming coverage distinct when testing against an unregistered TX."""
import numpy as np
from scipy.special import logsumexp

from . import band_growth as growth, growth_sign as sign
from .growth_sign import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-role-mixture-1'
ARMS=(*sign.ARMS[:5],'signed_gain','neutral_old','role_mixture')
PRIMARY='role_mixture'


def coordinates(z,old,added):
    # R73 stored t, (t-s)/added and the fractional residual reduction per arrival.
    if min(old,added)<1 or z.ndim!=2 or z.shape[1]!=3 or not np.isfinite(z).all():
        raise ValueError('Invalid role coverage')
    return np.column_stack(((z[:,0]-added*z[:,1])/old,z[:,2]))


def episodes(K,old):
    """Both unknown probes share exactly the same old/new counts as either positive group."""
    n=len(K)//5
    if K.shape!=(n*5,n*5) or old<3 or n-old<2:
        raise ValueError('Insufficient device blocks for two-role exclusion')
    ids=np.arange(n*5).reshape(n,5)
    for f in range(5):
        probe=ids[:,f]
        bank=np.delete(ids,f,axis=1)
        for i in range(old):
            for j in range(old,n):
                train=np.delete(bank,[i,j],axis=0).ravel()
                op=growth.Growth(K[np.ix_(train,train)],4,old-1)
                z=op(K[np.ix_(probe,train)],K[probe,probe])
                yield i,j,coordinates(z,old-1,n-old-1)


def calibration(K,old):
    groups=[[],[],[]]
    for i,j,x in episodes(K,old):
        groups[0].append(np.delete(x[:old],i,axis=0))
        groups[1].append(np.delete(x[old:],j-old,axis=0))
        groups[2].append(x[[i,j]])
    X=[np.concatenate(rows) for rows in groups]
    means=np.stack([v.mean(0) for v in X])
    diff=[v-mu for v,mu in zip(X,means,strict=True)]
    cov=sum(d.T@d/len(d) for d in diff)/3.
    slopes=(means[:2]-means[2])@np.linalg.pinv(cov,hermitian=True)
    intercept=-.5*np.sum(slopes*(means[:2]+means[2]),axis=1)
    return np.column_stack((slopes,intercept))


def ratios(h,z,old,rule):
    if rule.shape!=(2,3) or not np.isfinite(rule).all() or len(h)!=len(z):
        raise ValueError('Invalid likelihood parameters or input')
    features=coordinates(z,old,h.shape[1]-old)
    llr=features@rule[:,:2].T+rule[:,2]
    mass=np.column_stack([logsumexp(group,axis=1) for group in (h[:,:old],h[:,old:])])
    log_weight=mass-logsumexp(mass,axis=1,keepdims=True)
    new=log_weight[:,1]+llr[:,1]
    return np.column_stack((np.logaddexp(log_weight[:,0],new),
                             np.logaddexp(log_weight[:,0]+llr[:,0],new)))


def adjust(control,h,z,rule,old,likelihood):
    baseline=sign.adjust(control,h,z,rule,old)[:,-1]
    inc=np.tanh(.5*ratios(h,z,old,likelihood))
    return np.column_stack((control,baseline,control[:,None]+inc))


class Mixture(growth.Gain):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        if previous is not None:
            state.params[f'roles_{len(state.x)}']=calibration(state.gram,len(previous.x))
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts[1:]:
                rule=f[f'roles_{n}']
                if rule.shape!=(2,3) or not np.isfinite(rule).all():
                    raise ValueError('Invalid previous role model')
                state.params[f'roles_{n}']=rule
        return state

    def combine(self,prior,h,z):
        if len(self.counts)==1:
            return super().combine(prior,h,z)
        n=len(self.x)
        update=adjust(prior[:,6],h[:,n:2*n],z,self.params[f'gain_{n}'],self.counts[-2],
                      self.params[f'roles_{n}'])
        return np.column_stack((prior[:,:4],update))


class Membership(sign.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Mixture

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]

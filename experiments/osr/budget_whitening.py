"""Support-only conditional likelihoods after nuisance removal in kernel space."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor,cho_solve

from .budget_density import packet,kernels,train,apply,pool

PRIMARY='whitened_lr'
ARMS=(PRIMARY,'white_cos','geometry_lr','raw_centered','neural_white','physical_white',
      'log_mean_ratio','group_surprise','r244','anchor_lr')
FORMAT='enrollment-covariance-v1'


def blocks(g):
    # Positive-semidefinite kernels with unit diagonal. Group channels by physical meaning.
    return np.stack([g[:,:,0],g[:,:,1],g[:,:,2],g[:,:,3],g[:,:,4],g[:,:,5],g[:,:,6],
                     g[:,:,7],g[:,:,8],g[:,:,9]])


@dataclass(frozen=True)
class KernelMap:
    mean: np.ndarray
    grand: float
    axes: np.ndarray
    correction: np.ndarray
    norm: np.ndarray
    solve: tuple
    k: int

    @classmethod
    def fit(cls,g,n,ridge):
        N=len(g)
        k=N//n
        mu=g.mean(0)
        bar=float(mu.mean())
        gram=g-mu[None]-mu[:,None]+bar
        z=gram.reshape(n,k,N).mean(1)
        means=z.reshape(n,n,k).mean(2)
        # R G R where R removes each enrolled class mean.
        a=np.repeat(z,k,axis=0)
        within=gram-a-a.T+np.repeat(np.repeat(means,k,axis=0),k,axis=1)
        within=(within+within.T)*.5
        axes=np.eye(n).repeat(k,axis=0)/k
        if ridge is None:
            return cls(mu,bar,axes,np.zeros((N,n)),np.maximum(means.diagonal(),1.e-10),(),k)
        # Ridge on the effective occupied dimensions, not on the ambient coordinate count.
        scale=float(np.sum(within*within)/max(np.trace(within),1.e-9))
        within.flat[::N+1]+=max(1.e-6,ridge*scale)
        factor=cho_factor(within,lower=True,check_finite=False)
        dif=z.T-means.repeat(k,axis=0)
        remove=cho_solve(factor,dif,check_finite=False)
        norm=means.diagonal()-np.einsum('ij,ij->j',dif,remove)
        return cls(mu,bar,axes,remove,np.maximum(norm,1.e-10),factor,k)

    def transform(self,q):
        n=self.axes.shape[1]
        offset=q.mean(axis=1)
        K=q-self.mean[None]-offset[:,None]+self.grand
        q2=1.-2*offset+self.grand
        dots=K@self.axes
        if self.solve:
            r=K-dots.repeat(self.k,axis=1)
            dots=dots-r@self.correction
            q2-=np.einsum('ij,ji->i',r,cho_solve(self.solve,r.T,check_finite=False))
        q2=np.maximum(q2,1.e-10)[:,None]
        radius=self.norm[None]
        cosine=dots/np.sqrt(q2*radius)
        # Angular and absolute evidence are separate, including the residual of a query
        # after explaining its projection on one enrolled centroid.
        strength=dots-.5*radius
        negative_distance=2*strength-q2
        return np.stack((cosine,strength,negative_distance),axis=-1)


def prepare(g,n):
    return tuple(tuple(KernelMap.fit(m,n,r) for m in blocks(g)) for r in (.5,None))


def transform(q,table):
    return np.stack([np.stack([m.transform(t) for t,m in zip(blocks(q),models,strict=True)],axis=2)
                     for models in table],axis=2)


def splits(s):
    # probes, gallery names, metric (whitened vs. centered), kernel, statistic
    return [x.reshape(*s.shape[:2],-1) for x in
            (s[:,:,0],s[:,:,0,:,0],s,s[:,:,1],s[:,:,0,:5],s[:,:,0,5:])]


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    gallery: tuple
    space: str
    calibration: tuple
    table: tuple

    @classmethod
    def fit(cls,names,ids,bank,space):
        names,ids=tuple(names),tuple(ids)
        n=len(names)
        v=packet(bank)
        if len(ids)!=len(v[0]) or len(set(ids))!=len(ids) or len(set(names))!=n or len(ids)!=20*n:
            raise ValueError('Unmatched 20-shot support')
        gram=kernels(v,v)
        labels=np.repeat(np.arange(n),20)
        samples=[]
        mask=[]
        # Every nuisance map is re-estimated without its probe fold.
        for fold in range(5):
            p=np.arange(len(ids))%5==fold
            samples.append(transform(gram[p][:,~p],prepare(gram[~p][:,~p],n)))
            mask.append(labels[p,None]==np.arange(n))
        samples=np.concatenate(samples)
        truth=np.concatenate(mask)
        cal=tuple(train(x,truth) for x in splits(samples))
        return cls(names,ids,v,space,cal,prepare(gram,n))

    def score(self,v,proposal,reference,*,space):
        if (space!=self.space or proposal.shape!=(len(v[0]),len(self.names))
                or len(reference)!=len(v[0]) or not np.isfinite(proposal).all()):
            raise ValueError('Wrong support/frozen observation pairing')
        s=transform(kernels(v,self.gallery),self.table)
        models=[apply(x,a) for x,a in zip(splits(s),self.calibration,strict=True)]
        scores=[pool(z) for z in models]
        z=models[0]
        # Test whether non-top evidence helps if more than one name is plausible.
        v2=np.sort(z,axis=1)
        relative=(v2[:,-1]-v2[:,:-1].mean(1))/np.maximum(v2[:,:-1].std(1),.5)
        result=np.column_stack((*scores,.5*(scores[0]+reference),relative-3.,
                                 reference,scores[0]))
        if not np.isfinite(result).all():
            raise ValueError('Invalid membership estimates')
        return result,z

    def save(self,path):
        with Path(path).open('xb') as stream:
            np.savez(stream,names=self.names,ids=self.ids,space=self.space,format=FORMAT,
                     **{f'w{i}':w for i,w in enumerate(self.calibration)})

    @classmethod
    def load(cls,path,names,ids,bank,space):
        with np.load(path,allow_pickle=False) as f:
            if (tuple(names)!=tuple(f['names']) or tuple(ids)!=tuple(f['ids']) or
                    str(f['space'])!=space or str(f['format'])!=FORMAT or len(ids)!=len(bank[0])):
                raise ValueError('Different enrollment or front end')
            return cls(tuple(names),tuple(ids),packet(bank),space,tuple(f[f'w{i}'] for i in range(6)),
                       prepare(kernels(bank,bank),len(names)))

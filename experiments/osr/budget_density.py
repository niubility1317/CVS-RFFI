"""A support-only gallery likelihood ratio. No classifier labels are needed at inference."""
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp

PRIMARY='roster_lr'
ARMS=(PRIMARY,'top_lr','neural_lr','physical_lr','center_cos','proposal_gap','anchor_lr')
COORDINATES='local-projectors-and-two-feature-sets-v1'


def packet(v):
    x,a,b=(np.asarray(t) for t in v)
    if (x.ndim!=2 or x.shape[1]!=256 or not np.iscomplexobj(x)
            or a.ndim!=3 or a.shape!=b.shape or len(a)!=len(x) or a.shape[1]<4
            or not all(np.isfinite(t).all() for t in (x,a,b))):
        raise ValueError('Expected a physical packet and two matched branch tensors')
    return x,a,b


def bands(x):
    f=np.fft.fftshift(np.fft.fft(x,axis=1,norm='ortho'),axes=1)
    w=np.lib.stride_tricks.sliding_window_view(f[:,48:208],8,axis=1)[:,::4]
    return (w/np.maximum(np.linalg.norm(w,axis=2,keepdims=True),1.e-12)).transpose(1,0,2)


def kernels(q,v):
    x,a,b=packet(q)
    u,c,d=packet(v)
    def neural(f,g):
        return np.stack([s@t.T for s,t in zip(f.transpose(1,0,2),g.transpose(1,0,2),strict=True)])
    raw,other=neural(a,c),neural(b,d)
    score=(raw+other)*.5
    z=abs(bands(x)@bands(u).conj().transpose(0,2,1))**2
    sub=(z*z).mean(0)
    full=abs(x@u.conj().T)**2
    neural_mean=score.mean(0)
    return np.stack((raw.mean(0),other.mean(0),score[:3].mean(0),score[3],score[4:].mean(0),
                     full,z.mean(0),sub,(z**4).mean(0),sub*(1+neural_mean)*.5,
                     np.minimum(raw.mean(0),other.mean(0))*(.5+.5*full)),axis=-1)


def statistics(cross,ref,classes):
    """Query by class by kernel. Do not use batch statistics on the query side."""
    k=len(ref)//classes
    d=ref.shape[2]
    cube=cross.reshape(len(cross),classes,k,d)
    avg=cube.mean(2)
    high=np.partition(cube,k-3,axis=2)[:,:,-3:].mean(2)
    peak=cube.max(2)
    gram=ref.reshape(classes,k,classes,k,d)
    idx=np.arange(classes)
    within=gram[idx,:,idx,:,:]
    radius=(within.sum((1,2))-np.einsum('niid->nd',within))/(k*(k-1))
    other=gram.mean(axis=(1,3))
    norm=(other.sum(0)-other[idx,idx])/(classes-1)
    contrast=avg-avg.mean(1,keepdims=True)
    spread=np.sqrt(np.mean(contrast**2,axis=1,keepdims=True)+1.e-8)
    return np.stack((avg,high,peak,avg-.5*radius,avg-norm,contrast,contrast/spread),axis=3)


def train(x,labels):
    """Balanced genuine and impostor trials with an explicit, fixed ridge penalty."""
    X=x.reshape(-1,x.shape[-1])
    y=labels.reshape(-1).astype(float)
    weight=np.where(y>0,.5/y.sum(),.5/(len(y)-y.sum()))
    mu=weight@X
    sd=np.maximum(np.sqrt(weight@((X-mu)**2)),1.e-6)
    X=np.clip((X-mu)/sd,-6.,6.)
    def fun(beta):
        z=X@beta[:-1]+beta[-1]
        g=(expit(z)-y)*weight
        value=weight@(np.logaddexp(0,z)-y*z)+.005*beta[:-1]@beta[:-1]
        return value,np.r_[X.T@g+.01*beta[:-1],g.sum()]
    fit=minimize(fun,np.zeros(X.shape[1]+1),jac=True,method='L-BFGS-B',options={'maxiter':300})
    if not fit.success or not np.isfinite(fit.x).all():
        raise ValueError('Enrollment calibration failed: '+str(fit.message))
    return np.stack((mu,sd,fit.x[:-1],np.full_like(mu,fit.x[-1])))


def apply(x,cal):
    return np.clip((x-cal[0])/cal[1],-6.,6.)@cal[2]+cal[3,0]


def summaries(s):
    return (s.reshape(*s.shape[:2],-1),s[:,:,:5].reshape(*s.shape[:2],-1),
            s[:,:,5:9].reshape(*s.shape[:2],-1))


def pool(z):
    return logsumexp(z,axis=1)-np.log(z.shape[1])


@dataclass(frozen=True)
class Detector:
    names: tuple
    ids: tuple
    gallery: tuple
    gram: np.ndarray
    calibration: tuple
    center_cut: float
    space: str

    @classmethod
    def fit(cls,names,ids,v,space):
        names,ids=tuple(names),tuple(ids)
        n=len(names)
        x=packet(v)
        if (n<3 or len(set(names))!=n or len(ids)!=len(set(ids)) or len(x[0])!=len(ids)
                or len(ids)%n or (len(ids)//n) not in (5,10,20) or not space):
            raise ValueError('Inconsistent enrolled packet table')
        G=kernels(x,x)
        K=len(ids)//n
        labels=np.repeat(np.arange(n),K)
        # Every trial sees disjoint physical records in its probe and reference sets.
        trials=[]
        y=[]
        for fold in range(5):
            probe=np.arange(len(ids))%5==fold
            trials.append(statistics(G[probe][:,~probe],G[~probe][:,~probe],n))
            y.append(labels[probe,None]==np.arange(n))
        mask=np.concatenate(y)
        data=np.concatenate(trials)
        params=tuple(train(x,mask) for x in summaries(data))
        cosine=data[:,:,:2,0].mean(-1)
        impostor=np.where(mask,-np.inf,cosine).max(1)
        cut=.5*(np.median(impostor)+np.median(cosine[mask]))
        return cls(names,ids,x,G,params,float(cut),space)

    def score(self,v,proposal,*,space):
        n=len(self.names)
        if space!=self.space or proposal.shape!=(len(v[0]),n) or not np.isfinite(proposal).all():
            raise ValueError('Unmatched gallery or candidate coordinates')
        z=statistics(kernels(v,self.gallery),self.gram,n)
        all_lr,neural,physical=[apply(t,w) for t,w in zip(summaries(z),self.calibration,strict=True)]
        gap=np.sort(proposal,axis=1)[:,-2:]
        scores=np.column_stack((pool(all_lr),all_lr.max(1)-np.log(n),pool(neural),pool(physical),
                                z[:,:,:2,0].mean(-1).max(1)-self.center_cut,
                                gap[:,1]-gap[:,0]-.5,pool(all_lr)))
        if not np.isfinite(scores).all():
            raise ValueError('Nonfinite evidence')
        return scores,all_lr

    def save(self,path):
        with Path(path).open('xb') as stream:
            np.savez(stream,names=self.names,ids=self.ids,space=self.space,format=COORDINATES,
                     center=self.center_cut,**{f'w{i}':w for i,w in enumerate(self.calibration)})

    @classmethod
    def load(cls,path,names,ids,v,space):
        with np.load(path,allow_pickle=False) as f:
            if (tuple(names)!=tuple(f['names']) or tuple(ids)!=tuple(f['ids'])
                    or str(f['space'])!=space or str(f['format'])!=COORDINATES or len(ids)!=len(v[0])):
                raise ValueError('Changed registration or feature coordinates')
            return cls(tuple(names),tuple(ids),packet(v),kernels(v,v),tuple(f[f'w{i}'] for i in range(3)),
                       float(f['center']),space)

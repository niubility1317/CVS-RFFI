"""Bayesian temporal covariance verification from frozen C8 time/PA maps."""
import numpy as np
from scipy.special import multigammaln
from experiments.pamf_phase2_practical.io import require
from . import branch_correlation as branch
from .bispectrum_verifier import hidden,radial_fit,radial_score
from .oscillator_verifier import combine

VERSION="osr-c8-temporal-covariance-f0-2701-v1"
P=34
INPUT=(4,P,P)
WIDTH,AUX=4*P*P,4
REGIONS=((0,10),(10,15),(15,34))
METHODS=("joint","separate","diagonal","between","correlation","start","repeat","tail",
         "time","pa","mean","fluctuation","flat","per_cell","sum")
PRIMARY="joint"


def reduce_views(tensor):
    import torch
    require(tensor.ndim==3 and tensor.shape[0]==8 and tensor.shape[2]==136*64,"C8 activations required")
    x=tensor.reshape(8,-1,136,64).float()
    y=torch.cat((x[:,:,:,:10],x[:,:,:,10:45].reshape(8,-1,136,7,5).mean(3),x[:,:,:,45:]),dim=3)
    def parts(v):
        v=v-v.mean(2,keepdim=True)
        mean=v.mean(0,keepdim=True)
        def gram(z):
            a=(z.transpose(2,3)@z).mean(0)
            return a*P/a.diagonal(dim1=1,dim2=2).sum(1).clamp_min(1.e-12)[:,None,None]
        return gram(v),gram(mean),gram(v-mean)
    a,b,c=parts(y[:,:,:72])
    d,e,f=parts(y[:,:,72:])
    return torch.stack((a,d,.5*(b+e),.5*(c+f)),dim=1).flatten(1)


def encode(reader,iq,device,batch):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Aligned IQ required")
    _,z=branch.encode(reader,iq,device,batch,descriptor=hidden,width=WIDTH,reducer=reduce_views)
    return z.reshape(len(iq),*INPUT)


def measure(observation):
    require(observation.ndim==4 and observation.shape[1:]==INPUT and np.isfinite(observation).all(),
            "Expected time-position covariance descriptors")
    a=observation.astype(np.float64)
    require(np.allclose(a,a.swapaxes(2,3),rtol=1.e-5,atol=1.e-5) and
            np.allclose(a.trace(axis1=2,axis2=3),P,rtol=1.e-4),"Unnormalized temporal covariance")
    a=.5*(a+a.swapaxes(2,3))
    return a.reshape(len(a),WIDTH),P**2/(a*a).sum((2,3))


def logdet(a):
    sign,value=np.linalg.slogdet(a)
    require((sign>0).all() and np.isfinite(value).all(),"Invalid covariance determinant")
    return value


def conjugate_prior(support,df,scale):
    n,k,d=support.shape[:3]
    pooled=support.mean((0,1))
    psi=scale*(n*pooled+np.eye(d))/(n+1.)
    nu=scale+d+1
    return (psi[None],nu,psi+df*support.sum(1),nu+df*k,df)


def log_predictive(psi,nu,df,q):
    # The common pi constant cancels between the two predictive distributions.
    d=q.shape[-1]
    added=multigammaln(.5*(nu+df),d)-multigammaln(.5*nu,d)
    before=added+.5*nu*logdet(psi)
    output=[]
    for i in range(0,len(q),48):
        joint=psi[None]+df*q[i:i+48,None]
        output.append(before[None]-.5*(nu+df)*logdet(joint))
    return np.concatenate(output)


def posterior(model,q):
    base,nu,known,after,df=model
    return (log_predictive(known,after,df,q)-log_predictive(base,nu,df,q))/df


def calibrate(values,error):
    raw=values.reshape(*values.shape[:2],*INPUT)
    joint=.5*(raw[:,:,0]+raw[:,:,1])
    effective=P**2/(joint**2).sum((2,3))
    df=max(1,int(np.rint(np.median(effective))))
    scale=P+1
    blocks=(joint,*(joint[:,:,i:j,i:j] for i,j in REGIONS),*(raw[:,:,j] for j in range(4)))
    heads=[conjugate_prior(a,df,scale) for a in blocks]
    diagonal=joint.diagonal(axis1=-2,axis2=-1)
    separate=[conjugate_prior(diagonal[:,:,i,None,None],df,scale) for i in range(P)]
    flat=radial_fit(joint.reshape(*joint.shape[:2],1,-1))
    return (heads,separate,flat),dict(df=df,median_rank=float(np.median(effective)),
        branch_rank=np.median(error,axis=(0,1)).tolist(),flat_fraction=float(flat[-1][0]))


def scores(model,x,error):
    heads,separate,flat=model
    raw=x.reshape(len(x),*INPUT)
    q=.5*(raw[:,0]+raw[:,1])
    pieces=(q,*(q[:,i:j,i:j] for i,j in REGIONS),*(raw[:,j] for j in range(4)))
    full,a,b,c,t,p,mean,fluct=[posterior(m,d) for m,d in zip(heads,pieces,strict=True)]
    univariate=sum(posterior(m,q[:,i:i+1,i:i+1]) for i,m in enumerate(separate))
    spatial=radial_score(flat,q.reshape(len(x),1,-1))[:,:,0]
    block=a+b+c
    result=np.stack((full,block,univariate,full-block,full-univariate,a,b,c,t,p,mean,fluct,spatial,
                     full/P,full*heads[0][-1]),axis=2)
    require(np.isfinite(result).all(),"Nonfinite temporal evidence")
    return result


class Bank:
    """Retain only the sufficient input measurements of registered devices."""
    def __init__(self):
        self.names=self.ids=()
        self.values=np.empty((0,5,WIDTH))
        self.errors=np.empty((0,5,AUX))
        self.space=None

    def register(self,iq,names,ids,*,space):
        names,ids=tuple(names),tuple(ids)
        n=len(self.names)+len(names)
        require(space and self.space in (None,space) and names and n>=3 and
                len(set(self.names+names))==n and len(ids)==len(iq)==5*len(names)
                and len(set(self.ids+ids))==5*n,"Wrong enrollment or stale observations")
        x,e=measure(iq)
        values=np.concatenate((self.values,x.reshape(-1,5,WIDTH)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,AUX)))
        model,info=calibrate(values,errors)
        self.values,self.errors,self.model=values,errors,model
        self.names+=names
        self.ids+=ids
        self.space=space
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=VERSION,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors)

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e=z["values"],z["errors"]
            require(str(z["version"])==VERSION and space and space==str(z["space"]) and n>=3 and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,WIDTH) and e.shape==(n,5,AUX) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale support measurement state")
        obj=cls()
        obj.model=calibrate(x,e)[0]
        obj.values,obj.errors=x,e
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)

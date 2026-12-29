"""Exact integration of discrete enrollment phases for the nonconstant part of a PAMF orbit."""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from .oscillator_verifier import combine
from .bispectrum_verifier import radial_fit,radial_score

VERSION="osr-c8-orbit-marginal-f0-2701-v1"
METHODS=("posterior","mode","independent","pair_mode","pair_mean","pair_avg","best",
         "unaligned","temperature","mean","joint","increment","coherence","averaged")
PRIMARY="posterior"
INPUT=(8,976)
WIDTH,AUX=8*976,977
RELATIVE=np.vstack((np.zeros(4096,dtype=int),np.indices((8,)*4).reshape(4,-1)))
ABSOLUTE=np.indices((8,)*5).reshape(5,-1)
GAUGE=np.ravel_multi_index((ABSOLUTE[1:]-ABSOLUTE[:1])%8,(8,)*4)


def encode(reader,iq,device,batch):
    from experiments.pamf_phase2_practical import phase_orbit
    from experiments.pamf_phase2_practical.milkr.source_bridge import blocks
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Aligned WiSig record required")
    def aggregate(phases):
        require(len(phases)==8,"Expected C8 rotations")
        result=[]
        for f in phases:
            a=blocks(f)
            result.append(np.concatenate([a[0],*a[2:]],axis=1))
        return dict(orbit=np.stack(result,axis=1))
    return phase_orbit.extract(reader,iq,device,batch=batch,aggregate=aggregate,
                          phase_eighths=True,fast_transfer=True)[0]["orbit"]


def measure(observation):
    require(observation.ndim==3 and observation.shape[1:]==INPUT and np.isfinite(observation).all(),
            "Full C8 activations required")
    a=observation.astype(np.float64)
    mean=a.mean(1)
    z=(a-mean[:,None]).reshape(len(a),-1)
    norm=np.linalg.norm(z,axis=1)
    require((norm>1.e-8).all(),"Flat phase orbit")
    return z/norm[:,None],np.column_stack((mean,norm))


def correlations(q,s):
    """For each relative shift a, sum q[t]*s[t+a] over all t and all channels."""
    q,s=[np.fft.rfft(x.reshape(len(x),*INPUT),axis=1) for x in (q,s)]
    cross=np.stack([q[:,k].conj()@s[:,k].T for k in range(5)],axis=-1)
    return np.fft.irfft(cross,n=8,axis=-1)


def support_energy(cross):
    n=len(cross)//5
    energy=np.zeros((n,4096))
    groups=np.arange(n)*5
    for i in range(5):
        for j in range(i+1,5):
            values=cross[groups+i,groups+j]
            energy+=values[:,(RELATIVE[j]-RELATIVE[i])%8]
    return energy


def constants(d,r,k):
    det=(k-1)*np.log1p(-r)+np.log1p((k-1)*r)
    h=(1.-r)*(1.+(k-1)*r)
    return -.5*d*(det+k*(k-1)*r*r/h),d*r/h


def partition(a):
    return logsumexp(a,axis=-1)-np.log(a.shape[-1])


def correlation_fit(energy,d):
    def loss(r):
        c,beta=constants(d,r,5)
        return -float(c+partition(beta*energy).mean())
    grid=np.linspace(0.,.99,26)
    j=int(np.argmin([loss(r) for r in grid]))
    lo,hi=grid[max(0,j-1)],grid[min(25,j+1)]
    opt=minimize_scalar(loss,bounds=(lo,hi),method="bounded")
    require(opt.success,"Phase correlation fit failed")
    return float(min((0.,opt.x,grid[j]),key=loss))


def calibrate(values,error):
    n=len(values)
    z=values.reshape(-1,WIDTH)
    cross=correlations(z,z)
    label=np.arange(len(z))//5
    foreign=cross[label[:,None]!=label]
    d=float(np.clip(1./max(np.mean(foreign**2),1.e-12),1.,7.*976))
    energy=support_energy(cross)
    rho=correlation_fit(energy,d)
    c,beta=constants(d,rho,5)
    l=beta*energy
    logp=l-logsumexp(l,axis=1,keepdims=True)
    entropy=-(np.exp(logp)*logp).sum(1)
    means=radial_fit(error[:,:,:-1][:,:,None,:])
    return (z,energy,d,rho,means),dict(dimension=d,rho=rho,mean_log=float(c+partition(l).mean()),
          entropy=float(entropy.mean()),mean_top=float(np.exp(logp.max(1)).mean()),
          top_support_mean=float(energy.max(1).mean()/10.),
          other_peak=float(foreign.max(1).mean()))


def expand(energy):
    return energy[:,GAUGE].reshape(-1,8,8,8,8,8)


def joint_cpu(energy,cross,beta):
    """Each support shift is relative to the current probe, whose orientation is fixed."""
    parent=expand(energy)
    u=cross.reshape(-1,5,8)
    ans=[]
    for start in range(0,len(u),64):
        s=u[start:start+64]
        a=parent[np.arange(start,start+len(s))%len(parent)]
        for j in range(5):
            shape=[len(s)]+[1]*5
            shape[j+1]=8
            a+=s[:,j].reshape(shape)
        a=a.reshape(len(s),-1)
        peak=a.max(1)
        a-=peak[:,None]
        np.exp(beta*a,out=a)
        ans.append(np.column_stack((np.log(a.mean(1))+beta*peak,peak)))
    return np.vstack(ans).reshape(*cross.shape[:2],2)


def joint_cuda(energy,cross,beta):
    import torch
    from experiments.pamf_phase2_practical.fast_transfer import to_tensor,to_numpy
    with torch.inference_mode():
        parent=to_tensor(expand(energy),"cuda:0",np.float64)
        u=to_tensor(cross.reshape(-1,5,8),"cuda:0",np.float64)
        ans=[]
        for start in range(0,len(u),128):
            s=u[start:start+128]
            a=parent[torch.arange(start,start+len(s),device=u.device)%len(parent)]
            for j in range(5):
                shape=[len(s)]+[1]*5
                shape[j+1]=8
                a.add_(s[:,j].reshape(shape))
            a=a.reshape(len(s),-1)
            peak=a.amax(1)
            logmean=a.sub_(peak[:,None]).mul_(beta).exp_().mean(1).log_()+beta*peak
            ans.append(torch.stack((logmean,peak),dim=1))
        return to_numpy(torch.cat(ans,dim=0),np.float64).reshape(*cross.shape[:2],2)


def predict(model,x,error,*,accelerated):
    z,energy,d,r,means=model
    a,b=constants(d,r,5)
    c,t=constants(d,r,6)
    f,u=constants(d,r,2)
    cross=correlations(x,z).reshape(len(x),-1,5,8)
    joint=(joint_cuda if accelerated else joint_cpu)(energy,cross,t)
    posterior=c-a+joint[:,:,0]-partition(b*energy)[None]
    mode=c-a+t*joint[:,:,1]-b*energy.max(1)[None]
    pairs=f+partition(u*cross)
    independent=pairs.sum(2)
    pair_mode=f+u*cross.max(3)
    zero=c-a+(t-b)*energy[:,0]+t*cross[:,:,:,0].sum(2)
    avg=radial_score(means,error[:,None,:-1])[:,:,0]
    coherent=(joint[:,:,1]-energy.max(1)[None])/5.
    out=np.stack((posterior,mode,independent,pair_mode.mean(2),pairs.mean(2),partition(pairs),
                   pairs.max(2),zero,posterior/5.,avg,avg+posterior/5.,posterior-independent,
                   coherent,avg+pairs.mean(2)),axis=-1)
    require(np.isfinite(out).all(),"Nonfinite orbit likelihood")
    return out


def scores(model,x,error):
    if len(x)>=32:
        import torch
        if torch.cuda.is_available():
            return predict(model,x,error,accelerated=True)
    return predict(model,x,error,accelerated=False)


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

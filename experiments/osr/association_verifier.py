"""Device-wise agreement of clock and native views under a fixed assignment null."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import oscillator_verifier as clock
from .relation_verifier import NATIVE,INPUT,combine,encode,unit

VERSION="osr-assignment-u-c8-f0-crop24-v1"
WIDTH,AUX=NATIVE+1,1
FIELDS=("matched","all","paired","maximum","native","clock","time","pa","sig","identity","fft")
METHODS=FIELDS+("raw","raw_all","local","positive","negative")
PRIMARY="matched"


def measure(observation):
    require(observation.ndim==2 and observation.shape[1:]==INPUT and np.isfinite(observation).all(),
            "Need same-record native block and aligned IQ")
    y,v=clock.measure(observation[:,NATIVE:].reshape(-1,2,256))
    return np.column_stack((observation[:,:NATIVE],y[:,0])),v[:,0,:1]


def matching(a,b,mode="matched"):
    """Return affinity for each pair of devices; diagonal omits repeated support IDs."""
    k=a.shape[-1]
    i=np.arange(a.shape[1])
    values=a.mean(2)[:,:,None]*b.mean(2)[:,None,:]
    if mode=="all":
        return values
    paired=(a*b).mean(2)
    if mode=="matched":
        values[:,i,i]=(k*values[:,i,i]-paired)/(k-1)
    elif mode=="paired":
        values[:,i,i]=paired
    else:
        raise ValueError("Unknown pairing")
    return values


def assignment(values):
    """Exact permutation mean and variance for this fixed score matrix (no normal approximation)."""
    h=values-values.mean(1,keepdims=True)
    h-=h.mean(2,keepdims=True)
    n=h.shape[1]
    scale=np.sqrt((h*h).sum((1,2))/(n-1))
    local=h.diagonal(axis1=1,axis2=2)/scale[:,None].clip(1.e-12)
    return local.sum(1),local


def gallery(x,e):
    n,k=x.shape[:2]
    native=x[:,:,:NATIVE].reshape(n,k,8,320)
    mean=native.mean((0,1))
    f=x[:,:,-1]
    r=e[:,:,0]
    # Residual jitter in addition to the delete-one uncertainty of the clock estimator.
    extra=max(0.,float(f.var(1,ddof=1).mean()-r.mean()))
    return mean,unit(native-mean),f,r,extra


def evaluate(g,x,e):
    mean,v,f,err,extra=g
    q=unit(x[:,:NATIVE].reshape(-1,8,320)-mean)
    sim=np.einsum("bwc,nkwc->bnkw",q,v,optimize=True)
    a=sim.mean(3)
    variance=(e[:,0,None,None]+err[None]+2.*extra).clip(1.e-12)
    p=-.5*((x[:,-1,None,None]-f[None])**2/variance+np.log(variance))
    peak=p.max((1,2))
    b=np.exp(p-peak[:,None,None])
    main,local=assignment(matching(a,b))
    all_pairs=assignment(matching(a,b,"all"))[0]
    paired=assignment(matching(a,b,"paired"))[0]
    terms=[main,all_pairs,paired,local.max(1),a.mean(2).max(1),peak]
    for segment in ((2,),(4,),(5,6,7),(0,),(1,)):
        terms.append(assignment(matching(sim[:,:,:,segment].mean(-1),b))[0])
    return np.column_stack(terms),local


def episodes(x,e):
    """Positive and negative probes share the identical four-shot, n-1 gallery."""
    n=len(x)
    pos,neg=[],[]
    for j in range(5):
        for omitted in range(n):
            keep=np.arange(n)!=omitted
            model=gallery(np.delete(x[keep],j,axis=1),np.delete(e[keep],j,axis=1))
            u,_=evaluate(model,x[:,j],e[:,j])
            pos.append(u[keep])
            neg.append(u[omitted])
    return np.concatenate(pos),np.stack(neg)


def calibrate(values,error):
    positive,negative=episodes(values,error)
    a=positive.mean(0)
    b=negative.mean(0)
    v=.5*(positive.var(0,ddof=1)+negative.var(0,ddof=1))
    coefficient=np.maximum(a-b,0.)/v.clip(1.e-10)
    params=np.stack((a,b,v,coefficient))
    model=gallery(values,error)
    return (model,params),dict(fields=FIELDS,positive=len(positive),negative=len(negative),
              parameters=params.tolist(),extra=model[-1])


def scores(model,x,e):
    gallery_fit,(a,b,v,w)=model
    raw,local=evaluate(gallery_fit,x,e)
    z=w*(raw-.5*(a+b))
    n=local.shape[1]
    cols=[z[:,i:i+1] for i in range(z.shape[1])]
    cols.extend((raw[:,:1],raw[:,1:2],n*local,np.maximum(z[:,:1],0.),np.minimum(z[:,:1],0.)))
    return np.stack(np.broadcast_arrays(*cols),axis=2)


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
        require(space and self.space in (None,space) and names and n in (6,11,16,26) and (0,6,11,16)[(6,11,16,26).index(n)]==len(self.names) and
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
            require(str(z["version"])==VERSION and space and space==str(z["space"]) and n in (6,11,16,26) and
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

"""C8 bispectral phase coupling from read-only time and PA hidden activations."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import branch_correlation as branch
from .oscillator_verifier import combine

VERSION="osr-c8-bispectrum-pamf-f0-2701-crop24-v1"
SEGMENTS=((0,10),(10,45),(45,57),(57,64))
CHANNELS=branch.T+branch.P
GROUPS=("mean","power1","power2","power3","b11","b12","shifted","mismatch","magnitude")
INPUT=(len(GROUPS),CHANNELS,4,2)
WIDTH,AUX=int(np.prod(INPUT)),len(GROUPS)
METHODS=("coupled","b11","b12","power","average","shifted","mismatch","magnitude","power1",
         "power2","power3","time","pa","joint","contrast")
PRIMARY="coupled"


def hidden(time,pa):
    import torch
    return torch.cat((time,pa),dim=1).flatten(1)


def reduce_views(tensor):
    import torch
    require(tensor.ndim==3 and tensor.shape[0]==8 and tensor.shape[-1]==CHANNELS*64,
            "Expected eight aligned activation maps")
    maps=tensor.reshape(8,-1,CHANNELS,64).float()
    f=torch.fft.rfft(maps,dim=0,norm="forward")
    pieces=[]
    for start,stop in SEGMENTS:
        h=f[:4,:,:,start:stop]
        powers=(h.abs().square().mean(-1)).sqrt()
        rms=powers.square().sum(0).sqrt().clamp_min(1.e-7)
        def coupling(a,b,c):
            z=a*b
            den=(z.abs().square().mean(-1)*c.abs().square().mean(-1)).sqrt()
            return (z*c.conj()).mean(-1)/(den+1.e-6*rms**3)
        u=coupling(h[1],h[1],h[2])
        v=coupling(h[1],h[2],h[3])
        delay=coupling(h[1],h[1],h[2].roll(1,dims=-1))
        invalid=coupling(h[1],h[1],h[3])
        magnitude=.5*(u.abs()+v.abs())
        rows=torch.stack((h[0].mean(-1),powers[1],powers[2],powers[3],u,v,delay,invalid,magnitude),dim=1)
        pieces.append(torch.view_as_real(rows))
    return torch.stack(pieces,dim=3).flatten(1)


def encode(reader,iq,device,batch):
    """A forward hook is removed by branch.encode even on error. No model updates."""
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Bad aligned IQ")
    _,values=branch.encode(reader,iq,device,batch,descriptor=hidden,width=WIDTH,reducer=reduce_views)
    return values.reshape(len(iq),*INPUT)


def measure(observation):
    require(observation.ndim==5 and observation.shape[1:]==INPUT and np.isfinite(observation).all(),
            "Expected frozen C8 measurements")
    values=observation.astype(np.float64)
    norm=np.sqrt(np.square(values).sum((2,3,4)))
    return values.reshape(len(values),WIDTH),norm


def split(x):
    a=x.reshape(-1,*INPUT)
    pieces=[]
    for block in (a[:,:,:branch.T],a[:,:,branch.T:]):
        z=block.reshape(len(a),len(GROUPS),-1)
        pieces.append(z/np.maximum(np.linalg.norm(z,axis=-1,keepdims=True),1.e-10))
    return pieces


def radial_fit(a):
    # a has device, sample, block and coordinate axes.
    k=a.shape[1]
    centers=a.mean(1)
    mu=centers.mean(0)
    w=np.maximum(a.var(1,ddof=1).sum(-1).mean(0),1.e-10)
    b=np.maximum(centers.var(0,ddof=1).sum(-1)-w/k,0.)
    gain=b/(b+w/k)
    posterior=mu+gain[:,None]*(centers-mu)
    return mu,posterior,w*(1.+gain/k),w+b,b/(b+w)


def radial_score(model,x):
    mu,post,var,total,_=model
    def distance(y):
        return ((x*x).sum(2)[:,None]+(y*y).sum(2)[None]-2.*np.einsum("igd,jgd->ijg",x,y)).clip(0.)
    a=distance(post)/var
    b=distance(mu[None])/total
    return .5*np.log(total/var)+2.5*(np.log1p(.5*b)-np.log1p(.5*a))


def calibrate(values,error):
    n,k=values.shape[:2]
    heads=[radial_fit(b.reshape(n,k,len(GROUPS),-1)) for b in split(values)]
    return heads,dict(components=GROUPS,support_norm=np.median(error,axis=(0,1)).tolist(),
        time_fraction=heads[0][-1].tolist(),pa_fraction=heads[1][-1].tolist())


def scores(model,x,error):
    t,p=[radial_score(h,v) for h,v in zip(model,split(x),strict=True)]
    s=.5*(t+p)
    pair=s[:,:,4:6].mean(2)
    power=s[:,:,1:4].mean(2)
    result=np.stack((pair,s[:,:,4],s[:,:,5],power,s[:,:,0],s[:,:,6],s[:,:,7],s[:,:,8],s[:,:,1],
                     s[:,:,2],s[:,:,3],t[:,:,4:6].mean(2),p[:,:,4:6].mean(2),.5*(pair+power),
                     s[:,:,4]-s[:,:,6]),axis=2)
    require(np.isfinite(result).all(),"Invalid C8 evidence")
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

"""C8-equivariant support whitening and nomination conditioning for a five-shot gallery."""
import numpy as np
from scipy.optimize import minimize_scalar
from experiments.pamf_phase2_practical.io import require
from . import phase_integral_verifier as m
from .phase_integral_verifier import WIDTH,AUX,INPUT,encode,measure,combine
from .tilt_verifier import STAGES,fit_scale,centered

VERSION="osr-c8-equivariant-whitening-2701-v1"
METHODS=("selected","plain","whitened","original","relative","relative_raw","genuine","foreign",
         "nominal","unit_foreign","joint","difference","negative","mean")
PRIMARY="selected"
FOUR=np.vstack((np.zeros(512,dtype=int),np.indices((8,)*3).reshape(3,-1)))
SHIFT=np.indices((8,)*4).reshape(4,-1)
LOOKUP=np.ravel_multi_index((SHIFT[1:]-SHIFT[:1])%8,(8,)*3)


def whitening(support):
    # Imaginary frequencies occur in conjugate pairs. DC was removed per observation.
    N=len(support)
    freq=np.fft.rfft(support.reshape(N,*INPUT),axis=1,norm="ortho")
    modes=[]
    total=square=0.
    for j in range(1,5):
        f=freq[:,j]
        d,U=np.linalg.eigh(f@f.conj().T/N)
        keep=d>max(d[-1]*1.e-11,1.e-15)
        d=d[keep]
        basis=(U[:,keep].conj().T@f)/np.sqrt(N*d[:,None])
        modes.append((basis,d))
        factor=2 if j<4 else 1
        total+=factor*d.sum()
        square+=factor*(d@d)
    require(total>1.e-10 and square>1.e-15,"No resolvable C8 directions")
    gamma=square/total
    return [(V,1./np.sqrt(1.+d/gamma)-1.) for V,d in modes],float(gamma)


def transform(x,whitener):
    z=np.fft.rfft(x.reshape(len(x),*INPUT),axis=1,norm="ortho")
    for j,(V,shrink) in enumerate(whitener,start=1):
        z[:,j]+=((z[:,j]@V.conj().T)*shrink)@V
    a=np.fft.irfft(z,n=8,axis=1,norm="ortho").reshape(len(x),-1)
    return a/np.linalg.norm(a,axis=1,keepdims=True)


def field(z,k):
    cross=m.correlations(z,z)
    label=np.arange(len(z))//k
    foreign=cross[label[:,None]!=label]
    dimension=float(np.clip(1./max(np.mean(foreign**2),1.e-12),1.,7.*976))
    if k==5:
        energy=m.support_energy(cross)
        rho=m.correlation_fit(energy,dimension)
    else:
        require(k==4,"Four retained shots required in each fold")
        ix=np.arange(len(z)//4)*4
        energy=sum(cross[ix+i,ix+j][:,(FOUR[j]-FOUR[i])%8] for i in range(4) for j in range(i+1,4))
        def loss(r):
            c,t=m.constants(dimension,r,4)
            return -float(c+m.partition(t*energy).mean())
        grid=np.linspace(0.,.99,26)
        best=int(np.argmin([loss(r) for r in grid]))
        opt=minimize_scalar(loss,bounds=(grid[max(0,best-1)],grid[min(25,best+1)]),method="bounded")
        require(opt.success,"Fold correlation estimate failed")
        rho=float(min((0.,opt.x,grid[best]),key=loss))
    return (z,energy,dimension,rho,k),dict(rho=rho,dimension=dimension,other_peak=float(foreign.max(1).mean()),
                    mean_peak=float(energy.max(1).mean()/(k*(k-1)/2)))


def fit(values):
    n,k=values.shape[:2]
    z=values.reshape(n*k,-1)
    W,gamma=whitening(z)
    raw,old=field(z,k)
    adjusted,current=field(transform(z,W),k)
    return (raw,adjusted,W),dict(raw=old,white=current,gamma=gamma)


def integrate(model,x):
    z,energy,d,r,k=model
    a,b=m.constants(d,r,k)
    c,t=m.constants(d,r,k+1)
    corr=m.correlations(x,z).reshape(len(x),-1,k,8)
    if k==5:
        import torch
        method=m.joint_cuda if len(x)>=32 and torch.cuda.is_available() else m.joint_cpu
        post=method(energy,corr,t)[:,:,0]
    else:
        parent=energy[:,LOOKUP].reshape(len(energy),8,8,8,8)
        joint=parent[None].repeat(len(x),axis=0)
        for j in range(4):
            shape=[len(x),len(energy),1,1,1,1]
            shape[j+2]=8
            joint+=corr[:,:,j].reshape(shape)
        post=m.partition(t*joint.reshape(len(x),len(energy),-1))
    return c-a+post-m.partition(b*energy)[None]


def both(head,x):
    raw,white,W=head
    return np.stack((integrate(raw,x),integrate(white,transform(x,W))),axis=2)


def validate(picks,n):
    require(n in STAGES and picks.shape==(5*(n-6),) and picks.dtype.kind in "iu","Wrong nomination count")
    for start,stop in zip(STAGES,STAGES[1:]):
        if stop<=n:
            j=picks[5*(start-6):5*(stop-6)]
            require((j>=0).all() and (j<start).all(),"Nomination outside old prefix")


def calibrate(values,error,picks):
    n=len(values)
    validate(picks,n)
    true,foreign=[],[]
    for i in range(5):
        temp=fit(np.delete(values,i,axis=1))[0]
        true.append((both(temp,values[:,i]),np.arange(n)))
    for old,size in zip(STAGES,STAGES[1:]):
        if size>n:
            break
        rows=values[old:size].reshape(-1,WIDTH)
        names=picks[5*(old-6):5*(size-6)]
        foreign.append((both(fit(values[:old])[0],rows),names))
    def scales(rows):
        return [fit_scale([(x[:,:,k],y) for x,y in rows],1.) for k in (0,1)]
    a=scales(true)
    b=scales(foreign) if foreign else a
    head,info=fit(values)
    return (head,np.stack((a,b))),dict(**info,true=a,foreign=b,arrivals=n-6)


def scores(model,x,error):
    head,T=model
    v=both(head,x)
    raw,w=v[:,:,0],v[:,:,1]
    a,b=T
    ra,rb=centered(raw,a[0]),centered(raw,b[0])
    wa,wb=centered(w,a[1]),centered(w,b[1])
    diff=wa-wb
    unit=centered(w,1.)
    result=np.stack((diff,ra-rb,w,raw,unit,centered(raw,1.),wa,wb,unit-wb,wa-unit,
                     diff+(w-unit),w-raw,np.minimum(diff,0.),.5*(diff+ra-rb)),axis=2)
    require(np.isfinite(result).all(),"Invalid orbit odds")
    return result


class Bank:
    version=VERSION
    methods=METHODS
    factor_shape=(2,2)
    estimator=staticmethod(calibrate)
    predict=staticmethod(scores)

    def __init__(self):
        self.names=self.ids=()
        self.space=None
        self.values=np.empty((0,5,WIDTH))
        self.errors=np.empty((0,5,AUX))
        self.picks=np.empty(0,dtype=np.int64)

    def register(self,iq,names,ids,*,space,proposals=None):
        old=len(self.names)
        names,ids=tuple(names),tuple(ids)
        n=old+len(names)
        require(n in STAGES and (0,6,11,16)[STAGES.index(n)]==old and space and
                self.space in (None,space) and len(set(self.names+names))==n and
                len(ids)==len(iq)==5*len(names) and len(set(self.ids+ids))==5*n,
                "Expected next 5-shot support block")
        if old:
            require(isinstance(proposals,np.ndarray) and proposals.dtype.kind in "iu" and
                    proposals.shape==(len(iq),) and (proposals>=0).all() and (proposals<old).all(),
                    "Need exactly the old gallery decisions on the incoming block")
            picks=np.r_[self.picks,proposals.astype(np.int64)]
        else:
            require(proposals is None,"Initial registration has no previous decisions")
            picks=self.picks
        x,e=measure(iq)
        values=np.concatenate((self.values,x.reshape(-1,5,WIDTH)))
        errors=np.concatenate((self.errors,e.reshape(-1,5,AUX)))
        model,info=self.estimator(values,errors,picks)
        self.values,self.errors,self.picks=values,errors,picks
        self.model,self.space=model,space
        self.names+=names
        self.ids+=ids
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=self.version,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors,picks=self.picks,temperatures=self.model[-1])

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e,p=z["values"],z["errors"],z["picks"]
            temp=z["temperatures"]
            require(str(z["version"])==cls.version and space and space==str(z["space"]) and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,WIDTH) and e.shape==(n,5,AUX) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale nomination evidence")
        obj=cls()
        validate(p,n)
        require(temp.shape==cls.factor_shape and np.isfinite(temp).all(),"Missing calibrated choice factors")
        obj.model=(fit(x)[0],temp)
        obj.values,obj.errors,obj.picks=x,e,p
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in self.methods
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        r=self.predict(self.model,*measure(iq[None]))[0,self.names.index(name),self.methods.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)

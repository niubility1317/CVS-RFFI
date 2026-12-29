"""Learn a bounded, equal-prior pair contrast from registered observations alone."""
import numpy as np
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import conditional_pool_verifier as physics,innovation_verifier as direction
from .oscillator_verifier import combine

VERSION="osr-pair-relative-c8-f0-2701-crop24-v1"
NATIVE=8*320
INPUT=(NATIVE+512,)
WIDTH,AUX=NATIVE+physics.WIDTH+direction.WIDTH,physics.AUX+direction.AUX
VIEWS=("z_id","fft","time","frequency_readout","pa_local","sig_a","sig_b","sig_c")
FIELDS=VIEWS+physics.FIELDS+("projection","relative_size")
INDICES={"all":tuple(range(20)),"native":tuple(range(8)),"physical":tuple(range(8,20)),
         "drop_clock":tuple(i for i in range(20) if i!=8),"drop_projection":tuple(range(18))}
METHODS=("member","named","linear","native","physical","peak","others","top_two",
         "interaction","drop_clock","drop_projection","named_linear","named_native","named_physical",
         "negative","positive")
PRIMARY="member"


def encode(reader,iq,device,batch):
    from experiments.pamf_phase2_practical import phase_orbit as orbit
    from .gallery import views
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Need aligned IQ")
    f,_=orbit.extract(reader,iq,device,batch=batch,aggregate=orbit.ensemble_moments,
                      phase_eighths=True,fast_transfer=True)
    native=views(f,f)[:,:8].reshape(len(iq),NATIVE)
    return np.column_stack((native,iq.reshape(len(iq),512)))


def measure(observation):
    require(observation.ndim==2 and observation.shape[1:]==INPUT and np.isfinite(observation).all(),
            "Wrong packet features")
    iq=observation[:,NATIVE:].reshape(-1,2,256)
    x,e=physics.measure(iq)
    d,g=direction.measure(iq)
    return np.column_stack((observation[:,:NATIVE],x,d)),np.column_stack((e,g))


def unit(x):
    return x/np.linalg.norm(x,axis=-1,keepdims=True).clip(1.e-10)


def support(x,e):
    n,k=x.shape[:2]
    native=x[:,:,:NATIVE].reshape(n,k,8,320)
    mean=native.mean((0,1))
    centers=unit(native.mean(1)-mean)
    p=physics.gallery(x[:,:,NATIVE:-direction.WIDTH],e[:,:,:physics.AUX])
    d=direction.fit(x[:,:,-direction.WIDTH:],e[:,:,physics.AUX:])
    return mean,centers,p,d


def features(state,x,e):
    mean,centers,p,d=state
    native=unit(x[:,:NATIVE].reshape(-1,8,320)-mean)
    dot=np.einsum("bwc,nwc->bnw",native,centers,optimize=True)
    phys=physics.physical(p,x[:,NATIVE:-direction.WIDTH],e[:,:physics.AUX])
    t,_=direction.geometry(d,x[:,-direction.WIDTH:],e[:,physics.AUX:])
    # The physical log scores have very different scales, sometimes spanning several orders.
    y=np.concatenate((dot,np.arcsinh(phys),np.arcsinh(t[:,:,[0,7]])),axis=2)
    require(y.shape[-1]==len(FIELDS) and np.isfinite(y).all(),"Invalid paired observation")
    return y


def trials(values,error):
    out=[]
    for j in range(5):
        ref=support(np.delete(values,j,axis=1),np.delete(error,j,axis=1))
        out.append(features(ref,values[:,j],error[:,j]))
    return np.concatenate(out),np.tile(np.arange(len(values)),5)


def design(x,mode):
    d=x.shape[-1]
    z=x/np.sqrt(d)
    if mode=="linear":
        return z
    i,j=np.triu_indices(d)
    cross=z[...,i]*z[...,j]*np.where(i==j,1.,np.sqrt(2.))
    if mode=="quadratic":
        return cross
    return np.concatenate((z,cross),axis=-1)/np.sqrt(2.)


def fit(trial,y,block="all",mode="both"):
    n=trial.shape[1]
    a=trial[:,:,INDICES[block]]
    truth=np.arange(n)==y[:,None]
    positive=a[truth]
    negative=a[~truth]
    center=.5*(positive.mean(0)+negative.mean(0))
    scale=np.sqrt(.5*(((positive-center)**2).mean(0)+((negative-center)**2).mean(0))).clip(1.e-8)
    pos,neg=(design(np.tanh((u-center)/scale),mode) for u in (positive,negative))
    mean=.5*(pos.mean(0)+neg.mean(0))
    p,q=pos-mean,neg-mean
    cov=.5*(p.T@p/len(p)+q.T@q/len(q))
    b=.5*(p.mean(0)-q.mean(0))
    w=np.linalg.solve(cov+np.eye(len(b))/n,b)
    require(np.isfinite(w).all(),"Nonfinite registered contrast")
    stats=dict(block=block,mode=mode,dimension=len(w),positive=float(p.mean(0)@w),
               negative=float(q.mean(0)@w),norm=float(np.linalg.norm(w)),stationarity=float(np.linalg.norm(cov@w+w/n-b)),
               coefficients=w[:len(center)].tolist() if mode!="quadratic" else [])
    return (block,mode,center,scale,mean,w,n),stats


def ratios(coeff,t):
    block,mode,center,scale,mean,w,n=coeff
    x=np.tanh((t[:,:,INDICES[block]]-center)/scale)
    coef=(design(x,mode)-mean)@w
    return 2.*np.arctanh(np.clip(coef,-n/(n+2.),n/(n+2.)))


def calibrate(values,error):
    n=len(values)
    T,y=trials(values,error)
    coeff={}
    records=[]
    for key in (*INDICES,"linear","quadratic"):
        block,mode=(key,"both") if key in INDICES else ("all",key)
        coeff[key],info=fit(T,y,block,mode)
        records.append(info)
    return (support(values,error),coeff),dict(fields=FIELDS,records=records,true_count=5*n,
            wrong_count=5*n*(n-1),equal_prior=True,excluded_slots=5,clip=n/(n+2.))


def marginal(r):
    return logsumexp(r,axis=1,keepdims=True)-np.log(r.shape[1])


def compose(L):
    named=L["all"]
    n=named.shape[1]
    member=marginal(named)
    odds=np.exp(named)
    other=np.log((odds.sum(1,keepdims=True)-odds)/(n-1))
    two=marginal(np.sort(named,axis=1)[:,-2:])
    terms=(member,named,marginal(L["linear"]),marginal(L["native"]),marginal(L["physical"]),
           named.max(1,keepdims=True),other,two,marginal(L["quadratic"]),
           marginal(L["drop_clock"]),marginal(L["drop_projection"]),L["linear"],L["native"],L["physical"],
           np.minimum(0.,member),np.maximum(0.,member))
    return np.stack(np.broadcast_arrays(*terms),axis=2)


def scores(model,x,e):
    state,heads=model
    test=features(state,x,e)
    return np.concatenate([compose({k:ratios(v,t) for k,v in heads.items()}) for t in np.array_split(
        test,max(1,(len(test)+127)//128))])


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

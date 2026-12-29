"""Conditional matching and selection from past five-shot enrollments only."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import logsumexp,softmax
from experiments.pamf_phase2_practical.io import require
from . import oscillator_verifier as osc,coherence_verifier as fluct
from . import carrier_verifier as carrier,envelope_memory_verifier as env
from .tilt_verifier import STAGES,fit_scale
from .oscillator_verifier import combine

VERSION="osr-frozen-selection-physics-v1"
WIDTH,AUX=41,14
METHODS=("selected","true","foreign","match_gain","pick_gain","uncentered","flat","free",
         "phase","memory","without_cfo","carrier","equal","old","negative")
PRIMARY="selected"
FIELDS=("frequency","phase","amplitude","signed_phase","signed_amplitude",
        "image","cubic","lag","lead","marginal")
BLOCKS={"selected":tuple(range(1,10)),"phase":(1,2,3,4),"memory":(5,6,7,8,9),
        "free":tuple(range(10)),"without_cfo":tuple(range(1,10))}


def measure(iq):
    x,e=osc.measure(iq)
    y,q=fluct.measure(iq)
    z,r=env.measure(iq)
    return np.column_stack((x[:,0],y,z)),np.column_stack((e[:,0,0],q,r))


def gallery(x,e):
    v,u=x[:,:,0],e[:,:,0]
    freq=carrier.posterior(v,u,carrier.fit_noise(v,u)[0])
    phase=fluct.calibrate(x[:,:,1:19],e[:,:,1:3])[0]
    gmp=env.calibrate(x[:,:,19:],e[:,:,3:])[0]
    return freq,phase,gmp


def physical(state,x,e):
    freq,phase,gmp=state
    a=carrier.predictive(freq,x[:,0],e[:,0])[0]
    c=fluct.scores(phase,x[:,1:19],e[:,1:3])
    g=env.scores(gmp,x[:,19:],e[:,3:])
    return np.concatenate((a[:,:,None],c[:,:,[0,1,4,5]],g[:,:,[3,2,0,1,9]]),axis=2)


def offset(key):
    return 0. if key in ("free","without_cfo") else 1.


def learn(sets,key):
    # Conditional choice on the gallery visible on that packet. Each device has unit weight.
    indices=BLOCKS[key]
    weight=np.zeros(len(FIELDS))
    if not sets:
        return weight
    rows=[(offset(key)*x[:,:,0],np.tanh(.5*x[:,:,indices]),y) for x,y in sets]
    def objective(w):
        loss=.5*w@w
        grad=w.copy()
        for a,X,y in rows:
            ix=np.arange(len(y))
            score=a+X@w
            loss+=(logsumexp(score,axis=1)-score[ix,y]).sum()/5.
            p=softmax(score,axis=1)
            p[ix,y]-=1.
            grad+=np.einsum("ij,ijc->c",p,X)/5.
        return float(loss),grad
    opt=minimize(objective,np.zeros(len(indices)),method="L-BFGS-B",jac=True)
    require(opt.success and np.isfinite(opt.fun),"Invalid choice coefficient fit")
    weight[list(indices)]=opt.x
    return weight


def centered(a):
    return a-logsumexp(a,axis=1,keepdims=True)+np.log(a.shape[1])


def log_choice(x,key,w):
    return centered(offset(key)*x[:,:,0]+np.tanh(.5*x)@w)


def crossfit(x,e):
    n=len(x)
    true=[]
    for f in range(5):
        state=gallery(np.delete(x,f,axis=1),np.delete(e,f,axis=1))
        true.append(physical(state,x[:,f],e[:,f]))
    return np.concatenate(true),np.tile(np.arange(n),5)


def calibrate(values,error,picks):
    n=len(values)
    require(n in STAGES and picks.shape==(5*(n-6),) and picks.dtype.kind in "iu",
            "Need prefix-matched nominations")
    foreign=[]
    history=[]
    for old,size in zip(STAGES,STAGES[1:]):
        if size>n:
            break
        names=picks[5*(old-6):5*(size-6)]
        require((names>=0).all() and (names<old).all(),"Unregistered earlier name")
        head=gallery(values[:old],error[:old])
        X=physical(head,values[old:size].reshape(-1,WIDTH),error[old:size].reshape(-1,AUX))
        # Score the incoming proposals before any of their observed choices are fitted.
        prev=learn(foreign,"selected")
        gain=log_choice(X,"selected",prev)-centered(X[:,:,0])
        v=gain[np.arange(len(X)),names].reshape(-1,5).mean(1)
        history.append(dict(old=old,size=size,increment=float(v.mean()),device_sd=float(v.std())))
        foreign.append((X,names))
    true=[crossfit(values,error)]
    fits={}
    for key in BLOCKS:
        a=learn(true,key)
        b=learn(foreign,key) if foreign else a.copy()
        fits[key]=(a,b)
    a0=fit_scale([(x[:,:,0],y) for x,y in true],1.)
    b0=fit_scale([(x[:,:,0],y) for x,y in foreign],0.)
    return (gallery(values,error),fits,a0,b0),dict(history=history,devices=n-6,labels=FIELDS,
          genuine={k:a.tolist() for k,(a,b) in fits.items()},selected={k:b.tolist() for k,(a,b) in fits.items()},
          true_scale=a0,previous_scale=b0)


def scores(model,x,error):
    head,fits,a0,b0=model
    X=physical(head,x,error)
    L=X[:,:,0]
    ref=centered(L)
    def pair(key):
        a,b=fits[key]
        return log_choice(X,key,a),log_choice(X,key,b)
    def contrast(key):
        a,b=pair(key)
        return a-b
    a,b=pair("selected")
    delta=a-b
    raw=np.tanh(.5*X)@(fits["selected"][0]-fits["selected"][1])
    flat=centered(np.tanh(.5*X)@fits["selected"][0])-centered(np.tanh(.5*X)@fits["selected"][1])
    result=np.stack((delta,a,b,a-ref,b-ref,raw,flat,contrast("free"),contrast("phase"),
                     contrast("memory"),contrast("without_cfo"),ref,
                     centered(L+np.tanh(.5*X[:,:,1:]).mean(2))-ref,
                     centered(a0*L)-centered(b0*L),np.minimum(delta,0.)),axis=2)
    require(np.isfinite(result).all(),"Invalid conditional physical evidence")
    return result


class Bank:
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
        model,info=calibrate(values,errors,picks)
        self.values,self.errors,self.picks=values,errors,picks
        self.model,self.space=model,space
        self.names+=names
        self.ids+=ids
        return info

    def save(self,file):
        with file.open("xb") as stream:
            np.savez(stream,version=VERSION,space=self.space,names=self.names,ids=self.ids,
                     values=self.values,errors=self.errors,picks=self.picks)

    @classmethod
    def load(cls,file,names,ids,*,space):
        n=len(names)
        with np.load(file,allow_pickle=False) as z:
            x,e,p=z["values"],z["errors"],z["picks"]
            require(str(z["version"])==VERSION and space and space==str(z["space"]) and
                    tuple(names)==tuple(z["names"]) and tuple(ids)==tuple(z["ids"]) and
                    len(set(names))==n and len(set(ids))==len(ids)==5*n and
                    x.shape==(n,5,WIDTH) and e.shape==(n,5,AUX) and np.isfinite(x).all()
                    and np.isfinite(e).all(),"Stale nomination evidence")
        obj=cls()
        obj.model=calibrate(x,e,p)[0]
        obj.values,obj.errors,obj.picks=x,e,p
        obj.names,obj.ids,obj.space=tuple(names),tuple(ids),space
        return obj

    def verify(self,iq,name,margin,*,space,method=PRIMARY):
        require(space and space==self.space and name in self.names and method in METHODS
                and iq.shape==(2,256) and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)

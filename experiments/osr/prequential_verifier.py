"""Calibrate membership as a task on complete devices arriving in sequence."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import relation_verifier as pairs
from .relation_verifier import WIDTH,AUX,INPUT,combine,encode,measure

VERSION="osr-prequential-relation-f0-c8-crop24-v1"
STAGES=(6,11,16,26)
FIELDS=("full","linear","native","physical","peak","trimmed","gap")
METHODS=("matched","original","linear","native","physical","peak","trimmed","gap","signed",
         "latest","proxy","unscaled","plain","student","positive","negative")
PRIMARY="matched"


def gallery(x,e):
    """Fit a relation for a 4- or 5-shot gallery, without touching its evaluation probes."""
    n,k=x.shape[:2]
    t=[]
    for j in range(k):
        ref=pairs.support(np.delete(x,j,axis=1),np.delete(e,j,axis=1))
        t.append(pairs.features(ref,x[:,j],e[:,j]))
    trial=np.concatenate(t)
    y=np.tile(np.arange(n),k)
    heads=[]
    for block,mode in (("all","both"),("all","linear"),("native","both"),("physical","both")):
        heads.append(pairs.fit(trial,y,block,mode)[0])
    return pairs.support(x,e),heads


def evaluate(model,x,e):
    state,heads=model
    feature=pairs.features(state,x,e)
    return np.stack([pairs.ratios(v,feature) for v in heads],axis=2)


def statistics(logits):
    order=np.sort(logits[:,:,0],axis=1)
    top=order[:,-1]
    lower=pairs.marginal(order[:,:-1])[:,0]
    return np.column_stack((pairs.marginal(logits)[:,0,:],top,lower,top-lower))


def episode(v,e,n,stop):
    """Matched test on b old devices (one support slot held out) and whole arrivals."""
    positive,negative,proxy=[],[],[]
    for j in range(5):
        fitted=gallery(np.delete(v[:n],j,axis=1),np.delete(e[:n],j,axis=1))
        # Probes of all devices use exactly the same, fixed training set.
        logits=evaluate(fitted,v[:stop,j],e[:stop,j])
        full=statistics(logits)
        positive.append(full[:n])
        negative.append(full[n:])
        other=logits[:n][~np.eye(n,dtype=bool)].reshape(n,n-1,len(fitted[1]))
        proxy.append(statistics(other))
    return tuple(np.concatenate(x) for x in (positive,negative,proxy))


def normalize(positive):
    return positive.mean(0),positive.std(0,ddof=1).clip(1.e-8)


def estimate(negative):
    mu=negative.mean(0)
    # Positive scores have unit sample variance after per-episode standardization.
    return np.array([mu,.5*(1.+negative.var(0,ddof=1))])


def calibrate(values,error):
    n=len(values)
    arrivals=[]
    logs=[]
    for b,stop in zip(STAGES,STAGES[1:]):
        if stop>n:
            break
        pos,neg,unused=episode(values,error,b,stop)
        center,width=normalize(pos)
        standardized=(neg-center)/width
        arrivals.append(standardized)
        logs.append(dict(old=b,new=stop,old_count=len(pos),new_count=len(neg),
                         center=center.tolist(),width=width.tolist(),incoming=neg.mean(0).tolist(),
                         standardized=standardized.mean(0).tolist(),variance=standardized.var(0,ddof=1).tolist()))
    current,_,wrong=episode(values,error,n,n)
    offset,std=normalize(current)
    proxy=estimate((wrong-offset)/std)
    zero=np.stack((np.zeros(len(FIELDS)),np.ones(len(FIELDS))))
    global_pair=estimate(np.concatenate(arrivals)) if arrivals else zero
    latest=estimate(arrivals[-1]) if arrivals else zero
    params=(offset,std,global_pair,latest,proxy)
    diagnostics=dict(fields=FIELDS,history=logs,offset=offset.tolist(),std=std.tolist(),pooled=global_pair.tolist(),
                     latest=latest.tolist(),proxy=proxy.tolist(),current_count=len(current))
    return (gallery(values,error),params),diagnostics


def evidence(params,s):
    offset,std,fit,latest,proxy=params
    z=(s-offset)/std
    def affine(x,signed=False):
        mu,var=x
        gap=-mu if signed else np.maximum(-mu,0.)
        return gap*(z-.5*mu)/var
    ans=affine(fit)
    main=ans[:,:1]
    m,v=fit[:,0]
    delta=z[:,:1]
    heavy=2.5*(np.log1p((delta-m)**2/(2.*v))-np.log1p(delta**2/(2.*v))) if m<0 else main*0.
    return np.column_stack((main,s[:,0],ans[:,1:],affine(fit,True)[:,0],
                            affine(latest)[:,0],affine(proxy)[:,0],
                            (s[:,0]-offset[0]-.5*m*std[0]) if m<0 else main,
                            z[:,0],heavy,np.maximum(0.,main),np.minimum(0.,main)))


def scores(model,x,e):
    current,params=model
    vals=[]
    for a in np.array_split(np.arange(len(x)),max(1,(len(x)+127)//128)):
        t=evaluate(current,x[a],e[a])
        data=evidence(params,statistics(t))
        vals.append(np.broadcast_to(data[:,None],(len(a),t.shape[1],len(METHODS))))
    return np.concatenate(vals)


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

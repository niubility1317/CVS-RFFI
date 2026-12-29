"""Identity evidence given whole-gallery agreement, estimated on actual enrollment episodes."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import birth_witness_verifier as birth
from .birth_witness_verifier import guard,gallery,WIDTH,AUX,INPUT,encode,measure,combine,STAGES,validate

VERSION="osr-birth-schur-c8-v1"
FIELDS=("local","impact","residual","share")
METHODS=("schur","guarded","permutation","marginal","joint","shared","impact","residual","share",
         "random","veto","admit","current","evidence","marginal_only","joint_only","shared_only")
PRIMARY="schur"


def context(g,x,e):
    obs=birth.observe(g,x,e)
    # The sum over names of contributions in the library's scale is exactly the library statistic.
    full=obs[:,:,2].sum(1,keepdims=True)
    return np.concatenate((np.broadcast_to(full[:,:,None,:],(*obs.shape[:2],1,8)),obs[:,:,[1,2,0,3]]),axis=2)


def trials(values,error,b,n,names):
    pos,neg,reference=[],[],[]
    for j in range(5):
        g=gallery(np.delete(values[:b],j,axis=1),np.delete(error[:b],j,axis=1))
        f=context(g,values[:n,j],error[:n,j])
        pos.append(f[np.arange(b),np.arange(b)])
        new=f[b:]
        neg.append(new[np.arange(n-b),names[:,j]])
        reference.append(new.reshape(-1,len(FIELDS)+1,8))
    return tuple(np.concatenate(v) for v in (pos,neg,reference))


def pooled(history,field,random):
    pos,neg,cost=[],[],[]
    for a,b,c in history:
        def select(x):
            return np.column_stack((x[:,0],x[:,field+1]))
        pos.append(select(a))
        neg.append(select(c if random else b))
        # Each batch contributes mass proportional to the number of incoming records on either side.
        cost.append((np.full(len(a),len(b)/len(a)),np.full(len(neg[-1]),len(b)/len(neg[-1]))))
    def moments(values,w):
        m=np.average(values,axis=0,weights=w)
        z=values-m
        return m,(z.T*w)@z/w.sum()
    wp,wn=map(np.concatenate,zip(*cost))
    a,A=moments(np.concatenate(pos),wp)
    b,B=moments(np.concatenate(neg),wn)
    return a,b,.5*(A+B)


def fit(a,b,S,count):
    lam=len(a)/(len(a)+count)
    cov=(1.-lam)*S+lam*np.diag(S.diagonal().clip(1.e-9))
    d=a-b
    split=len(d)//2
    left,right=cov[:split,:split],cov[split:,split:]
    B=np.linalg.solve(left,cov[:split,split:]).T
    R=right-B@cov[:split,split:]
    wr=np.linalg.solve(R,d[split:]-B@d[:split])
    conditional=np.r_[-B.T@wr,wr]
    full=np.linalg.solve(cov,d)
    library=np.r_[np.linalg.solve(left,d[:split]),np.zeros(split)]
    marginal=np.r_[np.zeros(split),np.linalg.solve(right,d[split:])]
    w=np.column_stack((conditional,marginal,full,library))
    require(np.isfinite(w).all() and np.allclose(full,conditional+library,rtol=1.e-7,atol=1.e-9),
            "Inconsistent conditional likelihood factorization")
    return (.5*(a+b),w),dict(shrinkage=lam,separation=(d@w).tolist(),regression=float(np.linalg.norm(B)),
                 condition=float(np.linalg.cond(R)),error=float(abs(full-conditional-library).max()))


def calibrate(values,error,picks):
    validate(picks,len(values))
    states,parent=guard.calibrate(values,error)
    history,heads,logs=[],[],[]
    for b,n in zip(STAGES,STAGES[1:]):
        if n>len(values):
            break
        history.append(trials(values,error,b,n,picks[5*(b-6):5*(n-6)].reshape(-1,5)))
        coeffs=[]
        records=[]
        for i,rand in ((0,False),(1,False),(2,False),(3,False),(0,True)):
            pair,info=fit(*pooled(history,i,rand),n-6)
            coeffs.append(pair)
            records.append(dict(field="random" if rand else FIELDS[i],**info))
        positive=np.concatenate([x[:,3] for x,_,_ in history])
        negative=np.concatenate([y[:,3] for _,y,_ in history])
        old=birth.fit(positive[:,None,:],negative[:,None,:],n-6)
        heads.append((coeffs,old))
        logs.append(dict(n=n,records=records,positive=len(positive),negative=len(negative)))
    return (states,heads),dict(history=logs,stages=parent["stages"])


def extra(states,heads,x,e):
    result=np.zeros((len(x),states[-1][0],9))
    for (b,*_),(n,g,*_),(coeffs,old) in zip(states[:-1],states[1:],heads,strict=True):
        f=context(g,x,e)[:,b:n]
        for j,(k,(center,w)) in enumerate(zip((1,2,3,4,1),coeffs,strict=True)):
            y=(np.concatenate((f[:,:,0],f[:,:,k]),axis=2)-center)@w
            if j==0:
                result[:,b:n,:4]=y
            else:
                result[:,b:n,j+3]=y[:,:,0]
        result[:,b:n,8]=((f[:,:,3]-old[0])*old[1]).sum(2)
    return result


def scores(model,x,e):
    states,heads=model
    history=guard.scores(states,x,e)
    g=history[:,:,0]
    d=extra(states,heads,x,e)
    u,m,j,l,t,r,s,a,p=np.moveaxis(d,2,0)
    return np.stack((g+u,g,g+p,g+m,g+j,g+l,g+t,g+r,g+s,g+a,
                     g+np.minimum(u,0.),g+np.maximum(u,0.),history[:,:,1]+u,u,m,j,l),axis=2)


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
                and iq.shape==INPUT and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)

"""Integrate uncertain memory responses as likelihoods in the complex observation space."""
import numpy as np
from scipy.optimize import minimize
from experiments.pamf_phase2_practical.io import require
from .oscillator_verifier import combine
from . import envelope_memory_verifier as old

VERSION="osr-memory-integral-v1"
METHODS=("full","diagonal","fixed","static","past","future","past_added","future_added",
         "both_added","no_within","sum","legacy","marginal","image","legacy_all")
PRIMARY="full"
WIDTH,AUX=16+old.WIDTH,128+old.AUX
BLOCKS=(tuple(range(8)),(0,1),tuple(range(5)),(0,1,5,6,7))


def measure(iq):
    r,D=old.residual_design(old.observations(iq))
    x,e,noise=old.coefficients(r,D)
    adj=D.swapaxes(1,2).conj()/noise[:,None,None]
    H=(adj@D).reshape(len(x),64)
    z=(adj@r)[:,:,0]
    return np.column_stack((z.real,z.imag,x)),np.column_stack((H.real,H.imag,e))


def unpack(x,e):
    H=(e[...,:64]+1j*e[...,64:128]).reshape(*x.shape[:-1],8,8)
    z=x[...,:8]+1j*x[...,8:16]
    return .5*(H+H.swapaxes(-2,-1).conj()),z


def mv(A,b):
    return (A@b[...,None])[...,0]


def dot(a,b):
    return (a.conj()*b).sum(-1).real


def integrate(H,z,v):
    M=np.eye(H.shape[-1])+v*H
    C=np.linalg.inv(M)
    r=mv(C,z)
    return C@H,r,C,v*dot(z,r)-np.linalg.slogdet(M)[1]


def mean_model(A,u,b):
    F,f,C,term=integrate(A,u,b)
    P=F.sum(0)
    Sigma=np.linalg.inv(P)
    mu=Sigma@f.sum(0)
    return mu,Sigma,C,term.sum()+dot(mu,f.sum(0))-np.linalg.slogdet(P)[1]


def variance_gradient(C,delta,cov,v):
    # Conditional second moment of the random effect, including uncertain common mean.
    a=np.eye(C.shape[-1])-C
    projected=(a@cov*a.conj()).sum((-2,-1)).real
    return float(((dot(delta,delta)+projected)/v-np.trace(a,axis1=-2,axis2=-1).real).sum())


def reml(par,H,z):
    """Complex restricted log likelihood. One spherical device effect and one shot effect."""
    w,b=np.exp(par)
    T,t,C,term=integrate(H,z,w)
    A,u=T.sum(1),t.sum(1)
    mu,Sigma,G,rest=mean_model(A,u,b)
    d=b*mv(G,u-mv(A,mu))
    theta=mu+d
    V=b*G+G@Sigma@G.swapaxes(-1,-2).conj()
    g=variance_gradient(G,d,Sigma,b)
    a=w*mv(C,z-mv(H,theta[:,None,:]))
    h=variance_gradient(C,a,V[:,None],w)
    return float(.5*par@par-term.sum()-rest),par-np.array([h,g])


def select(H,z,cols):
    ix=np.array(cols)
    return H[...,ix[:,None],ix],z[...,ix]


def fit(H,z):
    opt=minimize(reml,np.zeros(2),args=(H,z),method="L-BFGS-B",jac=True,bounds=[(-12.,12.)]*2)
    require(opt.success and np.isfinite(opt.fun),"Restricted variance estimation failed")
    w,b=np.exp(opt.x)
    A,u=integrate(H,z,w)[:2]
    mu=mean_model(A.sum(1),u.sum(1),b)[0]
    return (w,b,mu),dict(within=float(w),between=float(b),steps=int(opt.nit),
                          before=reml(np.zeros(2),H,z)[0],after=float(opt.fun))


def prepare(H,z,params,diagonal=False):
    w,b,mu=params
    if diagonal:
        H=H*np.eye(H.shape[-1])
    A,u=integrate(H,z-mv(H,mu),w)[:2]
    A,u=A.sum(1),u.sum(1)
    return params,diagonal,A,u,integrate(A,u,b)[3]


def calibrate(values,error):
    H,z=unpack(values,error)
    power=np.median(H.diagonal(axis1=-2,axis2=-1).real,axis=(0,1))
    require((power>0).all(),"Unidentified memory direction")
    scale=1./np.sqrt(power)
    H,z=H*np.outer(scale,scale),z*scale
    heads,summary=[],[]
    for key,ix in zip(("full","static","past","future"),BLOCKS,strict=True):
        a,r=select(H,z,ix)
        par,info=fit(a,r)
        heads.append(prepare(a,r,par))
        summary.append(dict(key=key,**info))
    w,b,mu=heads[0][0]
    A,u=integrate(H,z,1.)[:2]
    fixed=mean_model(A.sum(1),u.sum(1),1.)[0]
    heads.extend((prepare(H,z,(w,b,mu),True),prepare(H,z,(1.,1.,fixed)),prepare(H,z,(0.,b,mu))))
    legacy=old.calibrate(values[...,16:],error[...,128:])[0]
    return (scale,heads,legacy),dict(models=summary,scale=scale.tolist())


def likelihood(head,H,z):
    (w,b,mu),diagonal,A,u,past=head
    if diagonal:
        H=H*np.eye(H.shape[-1])
    Q,q=integrate(H,z-mv(H,mu),w)[:2]
    null=integrate(Q,q,b)[3]
    def shared(s):
        return integrate(A[None]+Q[s,None],u[None]+q[s,None],b)[3]
    paired=np.concatenate([shared(slice(j,j+64)) for j in range(0,len(z),64)])
    return paired-null[:,None]-past[None]


def scores(model,x,error):
    scale,heads,legacy=model
    H,z=unpack(x,error)
    H,z=H*np.outer(scale,scale),z*scale
    full,static,past,future=[likelihood(h,*select(H,z,i)) for h,i in zip(heads[:4],BLOCKS,strict=True)]
    diag,fixed,no_within=[likelihood(h,H,z) for h in heads[4:]]
    prior=old.scores(legacy,x[:,16:],error[:,128:])
    result=np.stack((full/8.,diag/8.,fixed/8.,static/2.,past/5.,future/5.,(full-future)/3.,
                (full-past)/3.,(full-static)/6.,no_within/8.,full,
                prior[:,:,0],prior[:,:,9],prior[:,:,3],prior[:,:,8]),axis=2)
    require(np.isfinite(result).all(),"Nonfinite integrated likelihood")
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
                and iq.shape==(2,256) and np.isfinite(margin),"Wrong observation, rule or name")
        r=scores(self.model,*measure(iq[None]))[0,self.names.index(name),METHODS.index(method)]
        result=float(combine(margin,r))
        return dict(candidate=name,accepted=result>=0,output=name if result>=0 else None,margin=result)

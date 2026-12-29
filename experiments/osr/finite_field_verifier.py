"""Finite two-field dictionaries with exact tap support at both edges of a 256-sample input."""
import numpy as np
from scipy.optimize import nnls
from scipy.special import logsumexp
from experiments.pamf_phase2_practical.io import require
from . import pilot_ratio_verifier as pilot,integral_verifier as joint
from .tangent import ideal
from .preamble import align
from .oscillator_verifier import combine

VERSION="osr-finite-field-contrast-v1"
TAPS=np.arange(-9,11)
TIME=np.arange(200,256)
A=np.exp(-2j*np.pi/80*pilot.TONES[pilot.COMMON,None]*TAPS)
WIDTH,AUX=136,1
CUES=("full","inner","narrow","previous","interior","no_gain","isotropic")
METHODS=(*CUES,"diagonal","left_right","span","relative","negative","positive","total")
PRIMARY="full"


def blocks(taps):
    t=TIME[:,None]-taps
    short=(t>=0)&(t<200)
    long=(t>=200)&(t<256)
    s=ideal(t,False)*short
    l=ideal(t,True)*long
    return s,l,long


SHORT,LONG,MASK=blocks(TAPS)
B=SHORT+LONG
COMMON=pilot.TONES[pilot.COMMON]
G=np.exp(2j*np.pi/80*(TIME[:,None]-240)*COMMON)*pilot.LONG_COEF[pilot.COMMON]


def measure(iq):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Aligned 25 MHz IQ required")
    wave,_=align(iq)
    periods=wave[:,20:180].reshape(len(iq),8,20)
    short=periods.mean(1)
    noise=np.maximum((abs(periods-short[:,None])**2).sum((1,2))/(7.*20.),1.e-9)
    h=(np.fft.fft(short,axis=1)/20.)[:,COMMON//4]/pilot.SHORT_COEF
    y=np.column_stack((h,wave[:,TIME]))
    return np.column_stack((y.real,y.imag)),noise[:,None]


def observed(x):
    y=x[:,:68]+1j*x[:,68:]
    return y[:,:12],y[:,12:]


def profile(h,noise,n,narrow):
    empirical=h.T@h.conj()/len(h)-pilot.RATIO*noise.mean()*np.eye(12)
    use=abs(TAPS)<=4 if narrow else np.ones(len(TAPS),bool)
    d=A[:,use]
    basis=(d[:,None]*d[None].conj()).reshape(144,-1)
    power=np.zeros(len(TAPS))
    design=np.vstack((basis.real,basis.imag,12.*np.eye(use.sum())/np.sqrt(n)))
    power[use]=nnls(design,np.r_[empirical.real.ravel(),empirical.imag.ravel(),np.zeros(use.sum())])[0]
    require(power.sum()>1.e-10,"No pilot energy")
    return power


def prediction(h,noise,power):
    # Solve in standard-normal tap coordinates, including zero-power components.
    # Avoid subtracting nearly equal signal covariances at high SNR.
    root=np.sqrt(power)
    design=A*root
    v=pilot.RATIO*noise[:,None,None]
    inverse=np.linalg.inv(np.eye(len(TAPS))+(design.conj().T@design)/v)
    posterior=inverse*np.outer(root,root)
    taps=joint.mv((posterior@A.conj().T)/v,h)
    # At the transition only the long contribution is allowed to carry the relative distortion.
    mean=taps@B.T
    mlong=taps@LONG.T
    D=G[None]*np.einsum("tl,kl,il->itk",MASK,A,taps,optimize=True)
    omega=(B@posterior)@B.conj().T+noise[:,None,None]*np.eye(len(TIME))
    return mean,mlong,D,.5*(omega+omega.swapaxes(1,2).conj())


def systems(x,e,powers):
    h,obs=observed(x)
    noise=e[:,0]
    systems={}
    for narrow,power in enumerate(powers):
        mean,long,D,C=prediction(h,noise,power)
        raw=np.concatenate((long[:,:,None],(obs-mean)[:,:,None],D),axis=2)
        for lo,hi,key in ((0,56,"narrow" if narrow else "full"),(4,52,"previous" if narrow else "inner"),
                          (10,47,"interior")):
            if key=="interior" and narrow:
                continue
            if key=="previous":
                # Keep the original R195 computation for its matched numerical control.
                m,t,C0,_=pilot.conditional(h,noise,power[abs(TAPS)<=4])
                signal=np.concatenate((m[:,:,None],(obs[:,lo:hi]-m)[:,:,None],pilot.G[None]*t[:,None]),axis=2)
                systems[key]=pilot.eliminate(np.linalg.solve(np.linalg.cholesky(C0),signal))
                continue
            L=np.linalg.cholesky(C[:,lo:hi,lo:hi])
            white=np.linalg.solve(L,raw[:,lo:hi])
            systems[key]=pilot.eliminate(white)
            if key=="full":
                systems["no_gain"]=pilot.canonical(white[:,:,1],white[:,:,2:])
                systems["isotropic"]=pilot.eliminate(raw/np.sqrt(noise[:,None,None]))
    return systems


def calibrate(values,error):
    n=len(values)
    x,e=values.reshape(-1,WIDTH),error.reshape(-1,AUX)
    h=observed(x)[0]
    powers=tuple(profile(h,e[:,0],n,i) for i in (False,True))
    heads,rows={},[]
    for k,(H,z) in systems(x,e,powers).items():
        diag=np.median(H.diagonal(axis1=1,axis2=2).real,axis=0)
        require(diag.min()>0.,"Unobservable contrast")
        scale=1./np.sqrt(diag)
        H,z=pilot.normalize(H.reshape(n,5,12,12),z.reshape(n,5,12),scale)
        params,stats=joint.fit(H,z)
        heads[k]=(scale,joint.prepare(H,z,params))
        if k=="full":
            heads["diagonal"]=(scale,joint.prepare(H,z,params,True))
        rows.append(dict(mode=k,median_precision=float(np.median(diag)),**stats))
    return (powers,heads),dict(power=powers[0].tolist(),narrow=powers[1].tolist(),models=rows)


def scores(model,x,error):
    powers,heads=model
    tables=[]
    for lo in range(0,len(x),192):
        items=systems(x[lo:lo+192],error[lo:lo+192],powers)
        vals=[]
        for k in (*CUES,"diagonal"):
            scale,head=heads[k]
            H,z=pilot.normalize(*items["full" if k=="diagonal" else k],scale)
            vals.append(joint.likelihood(head,H,z)/12.)
        full,inner,narrow=vals[:3]
        relative=full-(logsumexp(12.*full,axis=1,keepdims=True)-np.log(full.shape[1]))/12.
        tables.append(np.stack((*vals,full-inner,full-narrow,relative,np.minimum(full,0.),
                                np.maximum(full,0.),full*12.),axis=2))
    out=np.concatenate(tables)
    require(np.isfinite(out).all(),"Nonfinite field scores")
    return out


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

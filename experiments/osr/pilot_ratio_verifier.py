"""Verify shared short/long WiSig pilot deviations with conditional channel uncertainty."""
import numpy as np
from scipy.optimize import nnls
from experiments.pamf_phase2_practical.io import require
from . import integral_verifier as joint
from .preamble import align
from .tangent import SHORT,LONG
from .oscillator_verifier import combine

VERSION="osr-pilot-response-posterior-v1"
# Every modeled lag must keep every long-field predictor inside [200,256).
TAPS=np.arange(-4,5)
TONES=np.r_[-26:0,1:27]
COMMON=TONES%4==0
TIME=np.arange(204,252)
SHORT_COEF=SHORT*(1.+1j)/np.sqrt(24.)
LONG_COEF=LONG/np.sqrt(52.)
F=np.exp(2j*np.pi/80*(TIME[:,None]-240)*TONES)
L=F*LONG_COEF
G=L[:,COMMON]
DELAY=np.exp(-2j*np.pi/80*TONES[:,None]*TAPS)
A=DELAY[COMMON]
B=L@DELAY
RATIO=12./160.
PROJECT=np.linalg.svd(F[:,~COMMON],full_matrices=True)[0][:,40:].conj().T
FIXED=PROJECT@G
HARD_NOISE=np.linalg.cholesky(np.eye(8)+RATIO*FIXED@FIXED.conj().T)
WIDTH,AUX=120,1
CUES=("conditional","gain_fixed","isotropic","flat","projected")
METHODS=(*CUES,"diagonal","prior","per_packet","relative","conflict","positive",
         "covariance_gain","gain_effect","broad_prior")
PRIMARY="conditional"


def measure(iq):
    require(iq.ndim==3 and iq.shape[1:]==(2,256) and np.isfinite(iq).all(),"Aligned 25 MHz record required")
    wave,_=align(iq)
    periods=wave[:,20:180].reshape(len(iq),8,20)
    short=periods.mean(1)
    noise=np.maximum((abs(periods-short[:,None])**2).sum((1,2))/(7.*20.),1.e-9)
    h=(np.fft.fft(short,axis=1)/20.)[:,TONES[COMMON]//4]/SHORT_COEF
    y=np.column_stack((h,wave[:,TIME]))
    return np.column_stack((y.real,y.imag)),noise[:,None]


def observed(x):
    y=x[:,:60]+1j*x[:,60:]
    return y[:,:12],y[:,12:]


def profile(x,e,n):
    h,_=observed(x)
    empirical=h.T@h.conj()/len(h)-RATIO*e.mean()*np.eye(12)
    basis=(A[:,None]*A[None].conj()).reshape(144,len(TAPS))
    design=np.vstack((basis.real,basis.imag,12.*np.eye(len(TAPS))/np.sqrt(n)))
    power=nnls(design,np.r_[empirical.real.ravel(),empirical.imag.ravel(),np.zeros(len(TAPS))])[0]
    require(power.sum()>1.e-10,"No measured channel energy")
    return power


def conditional(h,noise,power):
    K=(A*power)@A.conj().T
    J=(B*power)@A.conj().T
    C=(B*power)@B.conj().T
    P=np.linalg.inv(K+RATIO*noise[:,None,None]*np.eye(12))
    gain=J@P
    mean=joint.mv(gain,h)
    tones=joint.mv(K@P,h)
    uncertainty=C-gain@J.conj().T+noise[:,None,None]*np.eye(len(TIME))
    return mean,tones,.5*(uncertainty+uncertainty.swapaxes(1,2).conj()),P


def canonical(residual,D):
    adj=D.conj().swapaxes(1,2)
    H=adj@D
    return .5*(H+H.conj().swapaxes(1,2)),joint.mv(adj,residual)


def eliminate(raw):
    # Remove an unknown relative complex gain in the whitened metric.
    m=raw[:,:,:1]
    signal=raw[:,:,1:]
    power=(abs(m)**2).sum(1,keepdims=True)
    adjusted=signal-m*(m.conj()*signal).sum(1,keepdims=True)/np.maximum(1.e-20,power)
    return canonical(adjusted[:,:,0],adjusted[:,:,1:])


def direct_projection(h,y,noise):
    residual=y@PROJECT.T-h@FIXED.T
    D=FIXED[None]*h[:,None]
    wh=np.linalg.solve(HARD_NOISE[None],np.concatenate((residual[:,:,None],D),axis=2))
    wh/=np.sqrt(noise[:,None,None])
    return canonical(wh[:,:,0],wh[:,:,1:])


def systems(x,e,power):
    h,y=observed(x)
    noise=e[:,0]
    def packet(p):
        mean,tone,omega,_=conditional(h,noise,p)
        D=G[None]*tone[:,None]
        stack=np.concatenate((mean[:,:,None],(y-mean)[:,:,None],D),axis=2)
        return stack,np.linalg.solve(np.linalg.cholesky(omega),stack)
    raw,white=packet(power)
    flat=packet(np.full(len(TAPS),power.mean()))[1]
    return (eliminate(white),canonical(white[:,:,1],white[:,:,2:]),
            eliminate(raw/np.sqrt(noise[:,None,None])),eliminate(flat),direct_projection(h,y,noise))


def normalize(H,z,scale):
    return H*np.outer(scale,scale),z*scale


def calibrate(values,error):
    n=len(values)
    x,e=values.reshape(-1,WIDTH),error.reshape(-1,AUX)
    power=profile(x,e,n)
    heads,rows=[],[]
    for name,(H,z) in zip(CUES,systems(x,e,power),strict=True):
        diag=np.median(H.diagonal(axis1=1,axis2=2).real,axis=0)
        require(diag.min()>0.,"Unobservable pilot contrast")
        # The hard projection uses the physical scale and prior of the main coordinate system.
        scale=heads[0][0] if name=="projected" else 1./np.sqrt(diag)
        H,z=normalize(H.reshape(n,5,12,12),z.reshape(n,5,12),scale)
        if name=="projected":
            params=heads[0][1][0]
            info=dict(within=float(params[0]),between=float(params[1]),steps=0)
        else:
            params,info=joint.fit(H,z)
        normal=joint.prepare(H,z,params)
        if not heads:
            diagonal=joint.prepare(H,z,params,True)
            fixed=joint.prepare(H,z,(1.,1.,params[2]))
        heads.append((scale,normal))
        rows.append(dict(mode=name,median_precision=float(np.median(diag)),**info))
    singular=np.linalg.svd(PROJECT@F[:,COMMON],compute_uv=False)
    return (power,heads,diagonal,fixed),dict(power=power.tolist(),models=rows,singular=singular.tolist(),
                      retained=float(singular[0]/np.linalg.norm(F[:,COMMON],2)))


def scores(model,x,error):
    from scipy.special import logsumexp
    power,heads,diagonal,fixed=model
    vals=[]
    for (scale,head),(H,z) in zip(heads,systems(x,error,power),strict=True):
        H,z=normalize(H,z,scale)
        if not vals:
            diag=joint.likelihood(diagonal,H,z)/12.
            base=joint.likelihood(fixed,H,z)/12.
        vals.append(joint.likelihood(head,H,z)/12.)
    score,gain,iso,flat,hard=vals
    relative=score-(logsumexp(12.*score,axis=1,keepdims=True)-np.log(score.shape[1]))/12.
    result=np.stack((*vals,diag,base,12.*score,relative,np.minimum(score,0.),np.maximum(score,0.),
               score-iso,score-gain,score-flat),axis=2)
    require(np.isfinite(result).all(),"Invalid pilot posterior")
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

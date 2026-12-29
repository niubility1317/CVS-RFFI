"""Factor the complex evidence and profile a common nonnegative residual gain."""
import sys
import numpy as np
from . import aligned_forward as forward
from .aligned_forward import ramp,base,parent,prev,OBS,CONTROLS,split,paired

SPACE=forward.SPACE+"-factorized-v1"
REFERENCE=("ramp","joint","point","relative","stable_joint")
PARTS=("diagonal","cross","template_cross","probe_cross","volume","cosine","quadrature",
       "reversed_time","profile","free_sign","separate","raw_profile","restored_profile",
       "profile_relative")
MODES=REFERENCE+PARTS
ARMS=CONTROLS+MODES+tuple(k+"_link" for k in MODES)+tuple("locked_"+k for k in MODES)
PRIMARY="locked_profile"


def diag(A):
    return np.diagonal(A,axis1=-2,axis2=-1).real


def aggregate(normal,k):
    G,v=normal
    n=len(v)//k
    def pool(x):
        return x.reshape(n,k,*x.shape[1:]).sum(1)
    return pool(diag(G)),pool(v)


def terms(support,q):
    """Return X, -Q, T, L per path. Candidate and observation axes are separate."""
    g,b=(a[None] for a in support)
    h,w=(a[:,None] for a in q)
    c=1.+g+h
    x=2.*(b.conj()*w/c).sum(-1)
    cost=(abs(w)**2*g/((1.+h)*c)).sum(-1)
    template=-(abs(b)**2*h/((1.+g)*c)).sum(-1)
    volume=np.log1p(g*h/c).sum(-1)
    return x,cost,template,volume


def gain(x,cost):
    """Maximum of a*x-a**2*cost for a >= 0. Zero information gives zero gain."""
    return np.divide(np.maximum(x,0.)**2,4.*cost,out=np.zeros_like(cost),where=cost>0.)


def profile(parts):
    x,cost,template,volume=parts
    return (template+volume).mean(-1)+gain(x.real.mean(-1),cost.mean(-1))


def relative(value):
    return value-(value.sum(1,keepdims=True)-value)/(value.shape[1]-1)


def decompose(support,q):
    parts=terms(support,q)
    x,cost,t,l=parts
    score=profile(parts)
    a,b=(v[None] for v in support)
    h,w=(v[:,None] for v in q)
    c=1.+a+h
    u=(abs(b)**2/c).sum((-1,-2))
    v=(abs(w)**2/c).sum((-1,-2))
    denom=np.sqrt(u*v)
    cos=np.divide(x.real.sum(-1)/2.,denom,out=np.zeros_like(u),where=denom>0.)
    cross=x.real.mean(-1)
    pen=cost.mean(-1)
    off=t.mean(-1)
    log=l.mean(-1)
    reverse=terms(tuple(v[...,::-1] for v in support),q)
    separate=t+l+gain(x.real,cost)
    return np.stack((cross-pen+off+log,cross,cross+off,cross-pen,log,cos,
                     off+log+gain(x.imag.mean(-1),pen),profile(reverse),score,
                     off+log+gain(abs(cross),pen),separate.mean(-1),separate[:,:,0],
                     separate[:,:,1],relative(score)),axis=2)


def distances(support,q):
    n,k=support.shape[:2]
    bank=forward.sufficient(support.reshape(n*k,*OBS))
    data=forward.sufficient(q)
    model=forward.center_stats(bank,k)
    s=forward.normal(bank,model)
    z=forward.normal(data,model)
    stats=decompose(aggregate(s,k),(diag(z[0]),z[1]))
    joint,point,_,_=forward.predict(s,z,k)
    joint=joint.mean(2)
    steady=forward.center_stats(bank,k,field=1)
    stable=forward.predict(forward.normal(bank,steady,field=1),
                           forward.normal(data,steady,field=1),k)[0].mean(2)
    old=ramp.distances(support[:,:,:,:5,:],q[:,:,:5,:])[:,:,0]
    reference=np.stack((old,joint,point.mean(2),relative(joint),stable),axis=2)
    return np.concatenate((reference,stats),axis=2)


def calibration(x):
    return ramp.calibrate(x,score=distances)


def combine(history,controls,extra):
    return ramp.combine(history,controls,extra,modes=MODES,arms=ARMS)


def prepare(x):
    n,k=x.shape[:2]
    data=forward.sufficient(x.reshape(n*k,*OBS))
    model=forward.center_stats(data,k)
    return model,aggregate(forward.normal(data,model),k)


class Bank(forward.Bank):
    verifier="aligned_factorized"
    space=SPACE
    arms=ARMS
    modes=MODES
    primary=PRIMARY
    score=staticmethod(distances)
    calibration=staticmethod(calibration)
    combine=staticmethod(combine)

    def __init__(self):
        super().__init__()
        self.plans={}

    def claim_value(self,n,edge,j,k):
        if self.modes[k]!="profile":
            return super().claim_value(n,edge,j,k)
        # Registrations append only. A new prefix has its own support-only prior.
        if n not in self.plans:
            self.plans[n]=prepare(self.ramps[:n])
        model,stats=self.plans[n]
        H,w=forward.normal(forward.sufficient(edge),model)
        return profile(terms(tuple(v[j:j+1] for v in stats),(diag(H),w)))[0,0]


def run_frozen(*args):
    return ramp.run_frozen(*args,bank_type=Bank)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank,frozen=run_frozen,descriptor=paired)

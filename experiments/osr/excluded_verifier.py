"""Remove each claim before estimating the nuisance shift of its rival cohort."""
import numpy as np
from scipy.special import stdtr
from experiments.pamf_phase2_practical.io import require
from . import choice_verifier as prev_choice
from .choice_verifier import shot,prev,base,MODES,LINKS,POLICIES,nominate

SPACE="osr-excluded-claim-v1"
KINDS=("out","out_soft","one","in_both","out_mixed","new_guard","guard_all","tail",
       "soft","full","calibrated","paired","view","mixed","none")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+(
    "shot_log_ratio","shot_location","shot_correlation","out_shift","out_shift_soft")
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_out"


def reference(cross,gram,j,w):
    """Drop j before centering, estimating the pooled variances and normalizing choices."""
    n=gram.shape[1]//5
    keep=np.arange(n*5)//5!=j
    g=gram[:,keep,:]
    r,m,_=shot.measurements(cross[:,:,keep],g[:,:,keep],5)
    y=r[:,:,0]
    x=prev_choice.design(m,y)
    offsets=np.stack([prev_choice.expected(prev_choice.logp(x,v),y) for v in w],axis=1)
    # Predict a held-out mean from the other n-1 device means, all with the same centering.
    means=(cross-g.mean(1)[:,None,:]).mean(0).reshape(-1,n,5).mean(2)
    background=means[:,np.arange(n)!=j]
    diff=means[:,j]-background.mean(1)
    se=np.sqrt(n/(n-1))*background.std(1,ddof=1)
    t=np.divide(diff,se,out=np.zeros_like(diff),where=se>1.e-12)
    tail=stdtr(n-2,-t)
    evidence=-np.log(n*np.maximum(tail,1.e-300))
    return offsets,evidence


def weights(cut):
    return cut[[37,35],:2]


def center(raw,cut):
    # Leave all five records of one identity out. Its held-out records are foreign
    # to the n-1 five-shot reference. The fitted choice coefficients remain fixed.
    s=shot.packed(raw.reshape(-1,16,320))
    g=s@s.swapaxes(1,2)
    levels=[reference(g[:,5*j:5*j+5],g,j,weights(cut))[0] for j in range(len(raw))]
    return np.concatenate(levels).mean(0)


def evidence(x,q,cut):
    s=shot.packed(x.reshape(-1,16,320))
    g=s@s.swapaxes(1,2)
    cross=shot.packed(q)@s.swapaxes(1,2)
    results=[reference(cross,g,j,weights(cut)) for j in range(len(x))]
    shift=np.stack([v for v,_ in results],axis=1)-cut[41,:2]
    tail=np.stack([t for _,t in results],axis=1)
    return shift,tail


def contrasts(x,q,z,cut):
    table,detail=prev_choice.contrasts(x,q,z,cut[:41])
    n=len(x)
    shifts,tail=evidence(x,q,cut)
    y=detail[:,:,0]
    scales=cut[10:15].ravel()[:8].reshape(2,4)[:,0].copy()
    scales[1]+=cut[16,0]
    def shared(shift):
        return shot.spread_lr(y-shift,scales,n,5)
    out=shared(shifts[:,:,0])
    soft=shared(shifts[:,:,1])
    one=shot.spread_lr(y,(scales[0],scales[1]+shifts[:,:,0]),n,5)
    lp=prev_choice.logp(prev_choice.design(detail[:,:,1],y),weights(cut)[0])
    full_shift=prev_choice.expected(lp,y)-cut[41,0]
    inside=shared(full_shift[:,None])
    def prior(name):
        return table[:,:,prev_choice.KINDS.index(name)]
    guard=np.minimum(tail,0.)
    old=int(cut[41,2])
    arriving=(np.arange(n)>=old)&(old>0)
    parts=[out,soft,one,inside,.5*(out+prior("view")),out+guard*arriving,out+guard,tail]
    parts.extend(prior(key) for key in KINDS[8:])
    return np.stack(parts,axis=2),np.concatenate((detail,shifts),axis=2)


class Bank(prev_choice.Bank):
    version=SPACE
    shape=(42,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def fit(self,K,old):
        cut,info=super().fit(K,old)
        n=K.shape[1]//5
        offset=center(self.raw[n],cut)
        state=np.vstack((cut,np.r_[offset,old]))
        require(state.shape==self.shape and np.isfinite(state).all(),"Invalid held-out reference")
        return state,dict(**info,excluded=dict(center=offset.tolist(),old=old))

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)

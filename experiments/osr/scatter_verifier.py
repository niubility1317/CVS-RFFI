"""Conditional evidence from paired per-shot view residuals, support-calibrated only."""
import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import require
from . import excluded_verifier as previous
from .excluded_verifier import shot,prev,base,MODES,LINKS,POLICIES,nominate

SPACE="osr-paired-scatter-v1"
KINDS=("pattern","arrival","delta","diagonal","full","optimized","permuted","block","mapped",
       "native","raw_delta","level_mix","full_mix","out","none")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+("scatter_level","scatter_cross","scatter_between")
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_pattern"
P=16


def by_view(raw):
    return raw.reshape(-1,P,320).astype(float).transpose(1,0,2)


def scatter(cross,gram,k):
    # Each probe is centered against the registered gallery, never against other probes.
    n=gram.shape[1]//k
    require(cross.shape==(P,cross.shape[1],n*k) and gram.shape==(P,n*k,n*k)
            and n>=3 and k>=2,"Invalid scatter inputs")
    z=(cross-gram.mean(1)[:,None]).transpose(1,2,0).reshape(-1,n,k,P)
    level=z.mean((2,3))
    std=level.std(1,keepdims=True)
    prob=softmax(np.divide(level-level.mean(1,keepdims=True),std,
                           out=np.zeros_like(level),where=std>1.e-12),axis=1)
    x=z-z.mean(2,keepdims=True)
    cov=x.swapaxes(2,3)@x/(k-1)
    rms=np.sqrt(np.maximum(np.diagonal(cov,axis1=2,axis2=3).mean(1),1.e-16))
    return cov/rms[:,None,:,None]/rms[:,None,None,:],prob


def trials(raw):
    n=len(raw)
    x=by_view(raw)
    gram=x@x.swapaxes(1,2)
    blocks=np.arange(5*n).reshape(n,5)
    pos,neg,probs=[],[],[]
    for f in range(5):
        test=blocks[:,f]
        train=np.delete(blocks,f,axis=1)
        for hidden in range(n):
            keep=np.arange(n)!=hidden
            ix=train[keep].ravel()
            s,p=scatter(gram[:,test][:,:,ix],gram[:,ix][:,:,ix],4)
            pos.append(s[keep,np.arange(n-1)])
            neg.append(s[hidden])
            probs.append(p[hidden])
    return np.concatenate(pos),np.concatenate(neg),np.concatenate(probs)/(5*n)


def kernels(a,b,n):
    # One residual contrast per shot degree of freedom; the measured scale is
    # calibrated again on enrollment records instead of assuming 16 independent views.
    def model(x):
        return (n*x+P*np.diag(np.diag(x)))/(n+P)+1.e-6*np.eye(P)
    def form(x,y):
        return .5*(np.linalg.inv(y)-np.linalg.inv(x))
    x,y=model(a),model(b)
    full=form(x,y)
    diag=np.diag(.5*(1./np.diag(y)-1./np.diag(x)))
    block=np.zeros_like(full)
    for s in (slice(0,8),slice(8,16)):
        block[s,s]=form(x[s,s],y[s,s])
    mapped=block.copy()
    mapped[8:,8:]=0.
    return np.stack((diag,full,np.diag(np.diag(full)),block,mapped,block-mapped))


def projections(s,kernels):
    return s.reshape(-1,P*P)@kernels.reshape(-1,P*P).T


def calibrate(raw):
    n=len(raw)
    pos,neg,p=trials(raw)
    a=pos.mean(0)
    b=np.einsum("j,jab->ab",p,neg)
    forms=kernels(a,b,n)
    x,y=projections(pos,forms),projections(neg,forms)
    left,right=x.mean(0),p@y
    mu=.5*(left+right)
    diff=left-right
    cov=.5*((x-left).T@(x-left)/len(x)+((y-right).T*p)@(y-right))
    def slope(delta,var):
        return np.divide(delta,var,out=np.zeros_like(delta),where=var>1.e-12)
    weights=slope(diff,np.diag(cov))
    beta=cov[1,0]/max(cov[0,0],1.e-12)
    v=np.array([-beta,1.])
    residual=float(slope(v@diff[:2],v@cov[:2,:2]@v))
    params=np.r_[mu,weights,beta,residual,0.]
    state=np.vstack((np.r_[a.ravel(),b.ravel(),0.].reshape(-1,3),params.reshape(-1,3)))
    return state,dict(pos=len(pos),neg=len(neg),mu=mu.tolist(),weight=weights.tolist(),
                      beta=float(beta),residual=residual,delta=diff.tolist())


def score_scatter(s,cut,n):
    a,b=cut[:171].ravel()[:512].reshape(2,P,P)
    params=cut[171:].ravel()
    v=projections(s,kernels(a,b,n)).reshape(*s.shape[:2],6)-params[:6]
    beta,scale=params[12:14]
    delta=(v[:,:,1]-beta*v[:,:,0])*scale
    terms=np.moveaxis(v*params[6:12],-1,0)
    diag,full,permuted,block,mapped,native=terms
    # Averaging independent within-device permutations sets the cross terms
    # exactly to zero. Keep the original full-precision diagonal in this control.
    raw_delta=full-diag
    level=np.trace(s,axis1=-2,axis2=-1)/P
    off=(s.sum((-1,-2))-P*level)/(P*(P-1))
    between=s[:,:,:8,8:].mean((-1,-2))
    return (delta,diag,full,diag+delta,permuted,block,mapped,native,raw_delta),np.stack((level,off,between),axis=-1)


def contrasts(x,q,z,cut):
    old=int(cut[41,2])
    n=len(x)
    original,_=previous.contrasts(x,q,z,cut[:42])
    out=original[:,:,previous.KINDS.index("out")]
    raw=by_view(x)
    gram=raw@raw.swapaxes(1,2)
    pieces=[]
    for i in range(0,len(q),64):
        s,_=scatter(by_view(q[i:i+64])@raw.swapaxes(1,2),gram,5)
        terms,detail=score_scatter(s,cut[42:],n)
        pieces.append((np.stack(terms,axis=-1),detail))
    d=np.concatenate([v for v,_ in pieces])
    delta=d[:,:,0]
    new=(old>0)&(np.arange(n)>=old)
    scores=[out+delta,out+delta*new,*np.moveaxis(d,-1,0),out+d[:,:,1],out+d[:,:,2],out,np.zeros_like(out)]
    return np.stack(scores,axis=2),np.concatenate([r for _,r in pieces])


class Bank(previous.Bank):
    version=SPACE
    shape=(218,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def fit(self,K,old):
        cut,info=super().fit(K,old)
        extra,stats=calibrate(self.raw[K.shape[1]//5])
        state=np.vstack((cut,extra))
        require(state.shape==Bank.shape and np.isfinite(state).all(),"Invalid scatter calibration")
        return state,dict(**info,scatter=stats)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)

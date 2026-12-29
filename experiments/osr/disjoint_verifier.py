"""Measure whether two comparisons won by a proposed device can use disjoint shots."""
import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import require
from . import excluded_verifier as previous
from .excluded_verifier import shot,prev,base,MODES,LINKS,POLICIES,nominate

SPACE="osr-disjoint-votes-v1"
KINDS=("repeat","arrival","separate","win","twice","square","quadratic","complete","gap",
       "pooled","fixed","win_mix","twice_mix","out","none")
DETAIL=("win_rate","double_rate","old_win","old_double","win_rival_old","win_gap")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+DETAIL
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_repeat"


def disjoint(w):
    """Ordered pairs of entries with different row AND different column."""
    k=w.shape[-1]
    require(k>=2 and w.shape[-2]==k,"Need equally sized shot sets")
    total=w.sum((-1,-2))
    same_row=(w.sum(-1)**2).sum(-1)
    same_col=(w.sum(-2)**2).sum(-1)
    both=(w*w).sum((-1,-2))
    return total/k**2,(total**2-same_row-same_col+both)/(k*(k-1))**2


def average_best(scores,valid):
    chosen=np.where(valid,scores,-np.inf)
    winners=valid&(chosen==chosen.max(-1,keepdims=True))
    return winners/winners.sum(-1,keepdims=True)


def features(cross,gram,k,old):
    # Center each view using the current support only. Each coordinate is one physical record.
    n=gram.shape[-1]//k
    require(n>=3 and (not old or 2<=old<n),"Invalid rival cohort")
    z=(cross-gram.mean(1)[:,None]).mean(0).reshape(-1,n,k)
    mean=z.mean(-1)
    valid=~np.eye(n,dtype=bool)
    old_valid=valid&(np.arange(n)<(old or n))
    best=average_best(mean[:,None,:],valid)
    past=average_best(mean[:,None,:],old_valid)
    fixed=gram.mean(0).reshape(n,k,n,k).mean((1,3))
    dist=np.diag(fixed)[:,None]+np.diag(fixed)[None,:]-2*fixed
    near=average_best(-dist,valid)
    # No assumption that the k^2 comparisons of two shot sets are independent.
    w=.5+.5*np.sign(z[:,:,None,:,None]-z[:,None,:,None,:])
    first,second=disjoint(w)
    def select(a,b):
        return (a*b).sum(-1)
    u,v=select(first,best),select(second,best)
    std=mean.std(1,keepdims=True)
    standardized=np.divide(mean-mean.mean(1,keepdims=True),std,out=np.zeros_like(mean),where=std>1.e-12)
    gap=standardized-select(standardized[:,None,:],best)
    all_wins=select(first,valid)/(n-1)
    fixed_wins=select(first,near)
    # Scale the O(1/k) difference between sampling with and without replacement.
    values=np.stack((u,u*u,k*(v-u*u),v,gap,all_wins,fixed_wins),axis=-1)
    detail=np.stack((u,v,select(first,past),select(second,past),select(best,old_valid),gap),axis=-1)
    return values,detail,softmax(standardized,axis=1)


def calibrate(raw):
    n=len(raw)
    x=shot.packed(raw.reshape(-1,16,320))
    gram=x@x.swapaxes(1,2)
    blocks=np.arange(5*n).reshape(n,5)
    positive,negative,prob=[],[],[]
    for f in range(5):
        query=blocks[:,f]
        train=np.delete(blocks,f,axis=1)
        for absent in range(n):
            keep=np.arange(n)!=absent
            ix=train[keep].ravel()
            z,_,w=features(gram[:,query][:,:,ix],gram[:,ix][:,:,ix],4,0)
            positive.append(z[keep,np.arange(n-1)])
            negative.append(z[absent])
            prob.append(w[absent])
    a,b=np.concatenate(positive),np.concatenate(negative)
    p=np.concatenate(prob)/(5*n)
    ma,mb=a.mean(0),p@b
    S=.5*((a-ma).T@(a-ma)/len(a)+((b-mb).T*p)@(b-mb))
    # Keep a diagonal shrinkage term based only on the number of independent devices.
    S=(n*S+np.diag(np.diag(S)))/(n+1)
    varying=np.ptp(np.vstack((a,b)),axis=0)>1.e-12
    def affine(cols):
        cols=[j for j in cols if varying[j]]
        if not cols:
            return np.zeros(len(ma)+1)
        cov=S[np.ix_(cols,cols)]
        v=np.zeros(len(ma))
        v[cols]=np.linalg.pinv(cov,hermitian=True)@(ma-mb)[cols]
        return np.r_[v,-.5*v@(ma+mb)]
    forms=np.stack([affine(cols) for cols in ([0],[3],[1],[0,1],[0,1,2],[4],[5],[6])])
    return forms,dict(hidden=n*5,positive=len(a),negative=len(b),match=ma.tolist(),
                      unknown=mb.tolist(),conditional=(forms[4]-forms[3]).tolist())


def contrasts(x,q,z,cut):
    base_scores,_=previous.contrasts(x,q,z,cut[:42])
    out=base_scores[:,:,previous.KINDS.index("out")]
    n=len(x)
    old=int(cut[41,2])
    s=shot.packed(x.reshape(-1,16,320))
    gram=s@s.swapaxes(1,2)
    cross=shot.packed(q)@s.swapaxes(1,2)
    blocks=[features(cross[:,i:i+64],gram,5,old) for i in range(0,len(q),64)]
    values=np.concatenate([v for v,_,_ in blocks])
    detail=np.concatenate([d for _,d,_ in blocks])
    forms=cut[42:].ravel()[:64].reshape(8,8)
    terms=values@forms[:,:7].T+forms[:,7]
    win,twice,square,quad,complete,gap,pooled,fixed=np.moveaxis(terms,-1,0)
    delta=complete-quad
    new=(old>0)&(np.arange(n)>=old)
    parts=(out+delta,out+delta*new,delta,win,twice,square,quad,complete,gap,
           pooled,fixed,out+win,out+twice,out,np.zeros_like(out))
    return np.stack(parts,axis=2),detail


class Bank(previous.Bank):
    version=SPACE
    shape=(64,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def fit(self,K,old):
        cut,info=super().fit(K,old)
        forms,report=calibrate(self.raw[K.shape[1]//5])
        state=np.vstack((cut,np.r_[forms.ravel(),0.,0.].reshape(-1,3)))
        require(state.shape==self.shape and np.isfinite(state).all(),"Bad voting coefficients")
        return state,dict(**info,votes=report)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)

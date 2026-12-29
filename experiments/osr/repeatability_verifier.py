"""Test gallery membership via repeated support contrasts after removing the claim."""
import numpy as np
from scipy.special import softmax
from experiments.pamf_phase2_practical.io import require
from . import excluded_verifier as previous
from .excluded_verifier import shot,prev,base,MODES,LINKS,POLICIES,nominate

SPACE="osr-rival-repeatability-v1"
KINDS=("member","other","dual","positive","arrival","complete","location","pooled",
       "variance","mapped","native","uniform","strong","out","none")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
FIELDS=("peer_between","peer_within","peer_ratio","gallery_ratio","proxy_level")
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+FIELDS
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_member"


def ratio(z):
    # Log between-device variance of means relative to mean within-device variance.
    # The usual balanced ANOVA statistic is k times the unlogged ratio.
    means=z.mean(-1)
    between=means.var(-1,ddof=1)
    within=z.var(-1,ddof=1).mean(-1)
    b,w=np.log(np.maximum(between,1.e-18)),np.log(np.maximum(within,1.e-18))
    return np.stack((b,w,b-w),axis=-1)


def measurements(cross,gram,k):
    n=gram.shape[-1]//k
    require(n>=4 and k>1 and gram.shape==(2,n*k,n*k) and cross.shape==(2,cross.shape[1],n*k),
            "Invalid group measurements")
    # Group and probe are kept as two separate leading dimensions.
    all_z=(cross-gram.mean(1)[:,None]).reshape(2,-1,n,k)
    combined=all_z.mean(0)
    pooled=ratio(combined)[:,2]
    u=combined.mean(2)
    sd=u.std(1,keepdims=True)
    proxy=np.divide(u-u.mean(1,keepdims=True),sd,out=np.zeros_like(u),where=sd>1.e-12)
    # Centering must be performed again without the entire nominee's support.
    pieces=[]
    for j in range(n):
        keep=np.arange(n*k)//k!=j
        g=gram[:,keep,:][:,:,keep]
        z=(cross[:,:,keep]-g.mean(1)[:,None]).reshape(2,-1,n-1,k)
        b,w,f=ratio(z.mean(0)).T
        a,c=ratio(z)[:,:,2]
        pieces.append(np.stack((b,w,f,pooled,proxy[:,j],a,c),axis=1))
    return np.stack(pieces,axis=1)


def trials(raw):
    # In each fold the same support probe appears both with and without its true group.
    n=len(raw)
    x=shot.packed(raw.reshape(-1,16,320))
    gram=x@x.swapaxes(1,2)
    blocks=np.arange(5*n).reshape(n,5)
    pos,neg=[],[]
    for f in range(5):
        test=blocks[:,f]
        train=np.delete(blocks,f,axis=1)
        for hidden in range(n):
            keep=np.arange(n)!=hidden
            ix=train[keep].ravel()
            t=measurements(gram[:,test][:,:,ix],gram[:,ix][:,:,ix],4)
            # A known packet is deliberately assigned a different visible name.
            pos.append(t[keep][~np.eye(n-1,dtype=bool)].reshape(n-1,n-2,7))
            neg.append(t[hidden])
    return np.concatenate(pos),np.stack(neg)


def moments(x,kind):
    q=x[:,:,4]
    if kind=="uniform":
        w=np.full_like(q,1./q.shape[1])
    elif kind=="strong":
        high=q==q.max(1,keepdims=True)
        w=high/high.sum(1,keepdims=True)
    else:
        w=softmax(q,axis=1)
    weights=w.ravel()/len(q)
    a=x.reshape(-1,7)
    mu=weights@a
    return mu,((a-mu).T*weights)@(a-mu)


def model(a,b,kind):
    x,S=moments(a,kind)
    y,T=moments(b,kind)
    cov=.5*(S+T)
    diff=x-y
    scale=np.diag(cov)
    slope=np.divide(diff,scale,out=np.zeros(7),where=scale>1.e-12)
    return .5*(x+y),slope,diff


def calibrate(raw):
    pos,neg=trials(raw)
    mu,slope,diff=model(pos,neg,"soft")
    flat,hard=[model(pos,neg,key) for key in ("uniform","strong")]
    state=np.r_[mu,slope,flat[0][2],flat[1][2],hard[0][2],hard[1][2]].reshape(6,3)
    return state,dict(known=len(pos),foreign=len(neg),gap=diff.tolist(),center=mu.tolist(),
                      slopes=slope.tolist(),uniform=float(flat[1][2]),strong=float(hard[1][2]))


def contrasts(x,q,z,cut):
    n=len(x)
    old=int(cut[41,2])
    original,_=previous.contrasts(x,q,z,cut[:42])
    out=original[:,:,previous.KINDS.index("out")]
    s=shot.packed(x.reshape(-1,16,320))
    t=measurements(shot.packed(q)@s.swapaxes(1,2),s@s.swapaxes(1,2),5)
    fit=cut[42:].ravel()
    _,w,other,pooled,location,mapped,native=np.moveaxis((t-fit[:7])*fit[7:14],-1,0)
    uniform=(t[:,:,2]-fit[14])*fit[15]
    strong=(t[:,:,2]-fit[16])*fit[17]
    arriving=(old>0)&(np.arange(n)>=old)
    terms=[out+other,other,np.maximum(out,other),out+np.maximum(0.,other),out+other*arriving,
           out+pooled,location,pooled,w,mapped,native,uniform,strong,out,np.zeros_like(out)]
    return np.stack(terms,axis=-1),t[:,:,:5]


class Bank(previous.Bank):
    version=SPACE
    shape=(48,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS
    scores=staticmethod(contrasts)

    def fit(self,K,old):
        cut,info=super().fit(K,old)
        extra,stats=calibrate(self.raw[K.shape[1]//5])
        state=np.vstack((cut,extra))
        require(state.shape==Bank.shape and np.isfinite(state).all(),"Invalid repeatability calibration")
        return state,dict(**info,repeatability=stats)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        return super().verify(name,frames,space=space,arm=arm,probe=probe)

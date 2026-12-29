"""Estimate what each response vector adds after conditioning on its linear match."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import scale_prior_verifier as scale
from .renewal_verifier import sel
from .scale_prior_verifier import prev,base,MODES

SPACE="osr-view-conditional-v1"
KINDS=("conditional","residual","dependent","scalar","diagonal","top","selected","shared","none")
LINKS=("direct","difference","joint")
POLICIES=("floor","review","live")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("view_"+k for k in KINDS[:-1])+("enhanced_lr",)
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_conditional"


def density(mu,cov,B):
    """Homogeneous quadratic form for log p(B z), omitting d log(2 pi)/2."""
    v=B@cov@B.T
    sign,det=np.linalg.slogdet(v)
    require(sign>0,"Singular response model")
    M=np.column_stack((B,-B@mu))
    q=-.5*M.T@np.linalg.solve(v,M)
    q[-1,-1]-=.5*det
    return q


def forms(a,b,w,smooth,diagonal=False):
    """Joint LR minus the marginal LR of the fixed nomination axis."""
    p,q=a[1],b[1]
    shared=.5*(p+q)
    ridge=np.eye(6)*max(float(np.trace(shared))/6.*1.e-6,1.e-12)
    def regular(s):
        v=(1.-smooth)*s+smooth*shared+ridge
        return np.diag(np.diag(v)) if diagonal else v
    pos,neg=regular(p),regular(q)
    def contrast(basis):
        return density(a[0],pos,basis)-density(b[0],neg,basis)
    joint=contrast(np.eye(6))
    if not np.any(w):
        return joint,joint,np.zeros_like(joint)
    axis=w/np.linalg.norm(w)
    scalar=contrast(axis[None])
    # Discard the pooled linear regression on the nomination coordinate:
    # B (C_pos+C_neg) w = 0. Its residuals have zero pooled within-role correlation with L.
    null=np.linalg.svd(((pos+neg)@axis)[None],full_matrices=True)[2][1:]
    return joint-scalar,contrast(null),scalar


def calibrate(K,old):
    state,info=scale.radial.calibrate(K,old)
    true,vote,hard,foreign=sel.observations(K,old)
    n=K.shape[1]//5
    alpha=6./(6.+n)
    w=state[2:8,2]
    positive=sel.population(true)
    negative=sel.population(foreign)
    strongest=sel.population(hard)
    matched=sel.population(true,(n*vote+1./(n-1))/(n+1.))
    extra,residual,scalar=forms(positive,negative,w,alpha)
    params=np.stack((extra,residual,extra-residual,scalar,
                     forms(positive,negative,w,alpha,True)[0],
                     forms(positive,strongest,w,alpha)[0],
                     forms(matched,strongest,w,alpha)[0],
                     forms(positive,negative,w,1.)[0],np.zeros_like(extra)))
    require(np.isfinite(params).all(),"Bad conditional contrasts")
    return np.vstack((state,params.reshape(-1,3))),dict(**info,shrinkage=alpha)


def local(claim,member,lr,z,cut):
    h=scale.integrated(lr,cut[9,0],1.,4.)
    x=np.concatenate((z.transpose(0,2,1),np.ones((*lr.shape,1))),axis=-1)
    params=cut[10:].reshape(len(KINDS),7,7)
    d=np.einsum("bni,kij,bnj->bnk",x,params,x,optimize=True)
    c=claim[:,:,None]
    r=np.tanh(.5*member[:,:,None])
    candidate=c+.5*d
    diff=c+.5*(h-lr)[:,:,None]+.5*d
    both=np.maximum(c,r)+.5*d
    now=np.stack((np.maximum(candidate,r),np.maximum(diff,r),both),axis=-2)
    gate=np.minimum(c,np.tanh(.5*(h[:,:,None]+d-np.log(lr.shape[1]))))
    aux=np.concatenate((h[:,:,None],d[:,:,:-1],(lr+d[:,:,0])[:,:,None]),axis=-1)
    require(np.isfinite(now).all() and np.isfinite(gate).all(),"Invalid conditional decisions")
    return aux,now,gate


class Bank(prev.Bank):
    version=SPACE
    shape=(10+49*len(KINDS)//3,3)
    rules=prev.RULES+RULES
    fit=staticmethod(calibrate)

    def score_gallery(self,i,z,controls,history):
        cut=self.cuts[i]
        old=self.sizes[i-1] if i else 0
        require((history is None)==(not old) and (not old or
                history.shape==(len(z),old,len(ARMS))),"Wrong conditional history")
        v=self.evidence(z,None,old,cut)
        ref=prev.update(None if not old else history[:,:,:len(prev.ARMS)],controls,v,modes=MODES,cut=cut[:9])
        c=controls[:,:,base.REFERENCE.index("tangent_link")]
        r=controls[:,:,base.REFERENCE.index("clipped")]
        aux,now,gate=local(c,r,v[:,:,2],z,cut)
        out=[ref,aux]
        for mode in POLICIES:
            x=now.copy()
            if old:
                cols=[ARMS.index(mode+"_"+l+"_"+k) for l in LINKS for k in KINDS]
                before=history[:,:old,cols].reshape(now[:,:old].shape)
                x[:,:old]=scale.revise(mode,before,now[:,:old],gate[:,:old,None,:])
            out.append(x.reshape(*x.shape[:2],-1))
        return np.concatenate(out,axis=-1)

    def verify(self,name,frames,*,space,arm=PRIMARY):
        if arm in prev.RULES or arm==base.BASELINE:
            return super().verify(name,frames,space=space,arm=arm)
        require(space and space==self.space and name in self.names and arm in RULES,"Wrong space or rule")
        j=self.names.index(name)
        mode,link,key=arm.split("_")
        l,k=LINKS.index(link),KINDS.index(key)
        old=0
        score=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,c,r=frame
                require(z.shape==(6,n) and c.shape==r.shape==(n,),"Invalid response frame")
                lr=self.evidence(z[None],None,old,cut)[:,:,2]
                _,now,gate=local(c[None],r[None],lr,z[None],cut)
                x=now[0,j,l,k]
                score=x if score is None else scale.revise(mode,score,x,gate[0,j,k])
            old=n
        require(score is not None and np.isfinite(score),"Missing conditional decision")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)

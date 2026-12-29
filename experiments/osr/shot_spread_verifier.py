"""Within-device replication in frozen raw-path mapped and native enrollment features."""
import numpy as np
from scipy.special import digamma
from experiments.pamf_phase2_practical.io import require
from . import scale_prior_verifier as scale
from .scale_prior_verifier import prev,base,MODES

SPACE="osr-replicate-ratio-v1"
KINDS=("paired","mapped","native","permuted","conditional","mean","mean_paired","joint","none")
LINKS=("direct","difference","joint")
POLICIES=("floor","review","live")
RULES=tuple(a+"_"+b+"_"+k for a in POLICIES for b in LINKS for k in KINDS)
AUX=("h_conjugate",)+tuple("shot_"+k for k in KINDS[:-1])+("shot_log_ratio","shot_location","shot_correlation")
ARMS=prev.ARMS+AUX+RULES
PRIMARY="review_direct_paired"


def packed(x):
    """Average cosine across eight views in each of two groups. No restored coordinates."""
    require(x.ndim==3 and x.shape[1:]==(16,320) and np.isfinite(x).all(),"Expected raw feature views")
    return x.astype(float).reshape(len(x),2,-1).transpose(1,0,2)/np.sqrt(8.)


def measurements(cross,gram,k):
    n=gram.shape[-1]//k
    require(n>=3 and k>=3 and gram.shape==(2,n*k,n*k)
            and cross.shape==(2,cross.shape[1],n*k),"Incomplete shot matrix")
    # Dot products of query and support deviations from the gallery centroid.
    z=cross-gram.mean(1)[:,None,:]
    z=z-z.mean(2,keepdims=True)
    z=z.reshape(2,-1,n,k)
    a,b=z-z.mean(3,keepdims=True)
    va=(a*a).sum(-1)/(k-1)
    vb=(b*b).sum(-1)/(k-1)
    ab=(a*b).sum(-1)/(k-1)
    # A uniform permutation in one group has zero expected cross-covariance.
    var=np.stack(((va+vb+2*ab)*.25,va,vb,(va+vb)*.25),axis=-1)
    var=np.maximum(var,1.e-18)
    other=np.maximum((var.sum(1,keepdims=True)-var)/(n-1),1.e-18)
    ratio=np.log(var)-np.log(other)
    q=z.mean((0,3))
    mean=(q*n/(n-1))/np.sqrt(other[:,:,0])
    corr=ab/np.sqrt(np.maximum(va*vb,1.e-36))
    return ratio,mean,corr


def moments(log_ratio,mean,n,k):
    a=k-1
    b=(n-1)*a
    bias=digamma(.5*a)-digamma(.5*b)+np.log(b/a)
    return np.column_stack((mean,log_ratio-bias))


def trials(raw):
    n=len(raw)
    x=packed(raw.reshape(-1,16,320))
    K=x@x.swapaxes(1,2)
    blocks=np.arange(n*5).reshape(n,5)
    pos,neg=[],[]
    for f in range(5):
        train_ix=np.delete(blocks,f,axis=1)
        test=blocks[:,f]
        for absent in range(n):
            keep=np.arange(n)!=absent
            ix=train_ix[keep].ravel()
            ratios,mu,_=measurements(K[:,test][:,:,ix],K[:,ix][:,:,ix],4)
            j=np.arange(n-1)
            pos.append(moments(ratios[keep,j],mu[keep,j],n-1,4))
            neg.append(moments(ratios[absent],mu[absent],n-1,4))
    return np.concatenate(pos),np.concatenate(neg)


def train(raw):
    a,b=trials(raw)
    # Two log-scales per variance contrast, plus a conditional and a mean-only affine LR.
    estimates=np.stack((a.mean(0)[1:],b.mean(0)[1:]))
    avg=.5*(a[:,:2].mean(0)+b[:,:2].mean(0))
    diff=a[:,:2].mean(0)-b[:,:2].mean(0)
    S=.5*sum(np.cov(t[:,:2].T,bias=True) for t in (a,b))
    def row(v):
        w=v*(diff@v)/max(v@S@v,1.e-12)
        return np.r_[-w@avg,w]
    v=np.array([-S[0,1]/max(S[0,0],1.e-12),1.])
    affine=np.stack((row(v),row(np.array([1.,0.]))))
    return estimates,affine,dict(positive=len(a),negative=len(b),log_scales=estimates.tolist(),
                                gaps=diff.tolist(),conditional_slope=float(-v[0]))


def spread_lr(log_ratio,estimates,n,k):
    # log density in log F coordinates for each scale, constants cancel.
    a=k-1
    b=(n-1)*a
    def density(location):
        y=log_ratio-location+np.log(a/b)
        return .5*(a*y-(a+b)*np.logaddexp(0.,y))
    return density(estimates[0])-density(estimates[1])


def shot_scores(x,q,cut):
    n=len(x)
    s=packed(x.reshape(-1,16,320))
    raw=packed(q)
    ratios,mu,corr=measurements(raw@s.swapaxes(1,2),s@s.swapaxes(1,2),5)
    theta=cut[10:].ravel()
    scales=theta[:8].reshape(2,4)
    affine=theta[8:14].reshape(2,3)
    lr=spread_lr(ratios,scales,n,5)
    stats=moments(ratios[:,:,:1].reshape(-1,1),mu.ravel(),n,5).reshape(len(q),n,2)
    a=stats@affine[:,1:].T+affine[:,0]
    d=np.concatenate((lr,a,(a[:,:,1]+lr[:,:,0])[:,:,None],a.sum(2,keepdims=True),
                      np.zeros_like(mu[:,:,None])),axis=-1)
    return d,np.stack((ratios[:,:,0],mu,corr),axis=-1)


def local(c,r,lr,cut,d,detail):
    h=scale.integrated(lr,cut[9,0],1.,4.)
    a=c[:,:,None]
    b=np.tanh(.5*r[:,:,None])
    now=np.stack((np.maximum(a+.5*d,b),np.maximum(a+.5*(h-lr)[:,:,None]+.5*d,b),
                  np.maximum(a,b)+.5*d),axis=-2)
    gate=np.minimum(a,np.tanh(.5*(h[:,:,None]+d-np.log(lr.shape[1]))))
    aux=np.concatenate((h[:,:,None],d[:,:,:-1],detail),axis=-1)
    require(np.isfinite(now).all() and np.isfinite(aux).all(),"Nonfinite replication evidence")
    return aux,now,gate


class Bank(prev.Bank):
    version=SPACE
    shape=(15,3)
    rules=prev.RULES+RULES
    arms=ARMS
    kinds=KINDS

    @staticmethod
    def scores(x,probe,z,cut):
        return shot_scores(x,probe,cut)

    def bind_support(self,ref):
        require(ref.names[:len(self.names)]==self.names and ref.ids[:len(self.ids)]==self.ids
                and self.space in (None,ref.space),"Wrong shot reference")
        self.raw={}
        for b,_ in ref.stages:
            n=len(b.names)
            a=b.gate.x[:,:,:16]
            require(a.shape==(n,5,16,320) and tuple(b.names)==ref.names[:n] and tuple(b.ids)==ref.ids[:5*n]
                    and np.isfinite(a).all(),"Wrong shot prefix")
            self.raw[n]=a.copy()

    def fit(self,K,old):
        state,info=scale.radial.calibrate(K,old)
        n=K.shape[1]//5
        estimates,affine,details=train(self.raw[n])
        return np.vstack((state,np.r_[estimates.ravel(),affine.ravel(),0.].reshape(-1,3))),dict(**info,shots=details)

    def score_shots(self,i,z,controls,history,probe):
        old=self.sizes[i-1] if i else 0
        cut=self.cuts[i]
        n=self.sizes[i]
        require(probe.shape==(len(z),16,320) and z.shape==(len(probe),6,n)
                and (history is None)==(old==0) and (not old or history.shape==(len(z),old,len(self.arms))),
                "Wrong raw probe or history")
        values=self.evidence(z,None,old,cut)
        ref=prev.update(None if not old else history[:,:,:len(prev.ARMS)],controls,values,modes=MODES,cut=cut[:9])
        c=controls[:,:,base.REFERENCE.index("tangent_link")]
        r=controls[:,:,base.REFERENCE.index("clipped")]
        aux,now,gate=local(c,r,values[:,:,2],cut,*self.scores(self.raw[n],probe,z,cut))
        out=[ref,aux]
        for mode in POLICIES:
            x=now.copy()
            if old:
                cols=[self.arms.index(mode+"_"+l+"_"+k) for l in LINKS for k in self.kinds]
                before=history[:,:old,cols].reshape(now[:,:old].shape)
                x[:,:old]=scale.revise(mode,before,now[:,:old],gate[:,:old,None,:])
            out.append(x.reshape(*x.shape[:2],-1))
        return np.concatenate(out,axis=-1)

    def verify(self,name,frames,*,space,arm=PRIMARY,probe=None):
        if arm in prev.RULES or arm==base.BASELINE:
            return super().verify(name,frames,space=space,arm=arm)
        require(space and space==self.space and name in self.names and arm in self.rules and
                probe is not None and probe.shape==(16,320),"Wrong space, raw views or rule")
        j=self.names.index(name)
        mode,link,key=arm.split("_",2)
        l,k=LINKS.index(link),self.kinds.index(key)
        old=0
        score=None
        for n,cut,frame in zip(self.sizes,self.cuts,frames,strict=True):
            if j<n:
                z,c,r=frame
                require(z.shape==(6,n) and c.shape==r.shape==(n,),"Wrong shot frame")
                lr=self.evidence(z[None],None,old,cut)[:,:,2]
                _,now,gate=local(c[None],r[None],lr,cut,*self.scores(self.raw[n],probe[None],z[None],cut))
                x=now[0,j,l,k]
                score=x if score is None else scale.revise(mode,score,x,gate[0,j,k])
            old=n
        require(score is not None and np.isfinite(score),"Missing shot decision")
        return dict(candidate=name,margin=float(score),accepted=bool(score>=0),output=name if score>=0 else None)

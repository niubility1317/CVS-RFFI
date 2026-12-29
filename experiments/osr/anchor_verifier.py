"""Dynamic OSR on six kernel response fields. Inputs have no restoration-network parameters."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import partial_identity, band_span

SPACE="osr-anchor-kernels-v1"
REFERENCE=("plane_margin","tangent_link","clipped","locked_plane","locked_tangent",
           "locked_clipped","locked_joint","locked_profile")
MODES=("incumbent","all_rivals","retained","shifted","uncentered","cross_view",
       "contrast","direct","first_six","strength")
POLICIES=("birth","always","old")
RULES=tuple(action+"_"+key for action in POLICIES for key in MODES)
ARMS=REFERENCE+MODES+RULES
PRIMARY="birth_incumbent"
BASELINE="locked_clipped"


def precision(models):
    p=np.stack([m.solve for m in models])
    d=np.sqrt(p.diagonal(axis1=1,axis2=2))
    return p/d[:,:,None]/d[:,None,:]


def deleted(response,pi):
    """Delete the candidate column in the ridge system, leaving preprocessing fixed."""
    require(response.ndim==3 and pi.shape==(response.shape[1],response.shape[2],response.shape[2])
            and np.isfinite(response).all() and (abs(response)<1).all(),"Invalid partial correlations")
    u=response/np.sqrt(1.-response**2)
    v=u[:,:,:,None]
    diff=u[:,:,None,:]-v*pi
    other=(1.-pi*pi).clip(min=0.)
    den=np.sqrt(diff**2+(1.+v*v)*other)
    r=np.divide(diff,den,out=np.zeros_like(diff),where=den>0.)
    return r*(1.-np.eye(pi.shape[-1]))


def indices(n,old):
    h=min(n,old or n)
    ix=np.arange(h)
    # Exclude the candidate only when it is present among the anchors.
    return ix[None]!=np.arange(n)[:,None]


def angles(x,p,mask,*,center=True):
    """Cosine similarity of two anchor profiles by path, excluding the candidate."""
    width=mask.shape[1]
    def trim(a):
        a=a[...,:width]*mask
        if center:
            a=a-mask*(a.sum(-1,keepdims=True)/mask.sum(-1,keepdims=True))
        return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1.e-12)
    return (trim(x)*trim(p)).sum(-1)


def scores(response,pi,old):
    n=response.shape[-1]
    require(response.shape[1]==6 and n>=4 and (old==0 or 3<=old<n),"Wrong cohort")
    x=deleted(response,pi)
    profile=-pi
    mask=indices(n,old)
    centered=angles(x,profile,mask)
    main=centered.mean(1)
    retained=np.broadcast_to(response[:,:,None],x.shape)
    # Rotate only the eligible anchors; never bring the diagonal back into the comparison.
    shifted=np.zeros_like(pi)
    for j in range(n):
        cols=np.flatnonzero(mask[j])
        shifted[:,j,cols]=profile[:,j,np.roll(cols,1)]
    return np.stack((main,angles(x,profile,indices(n,0)).mean(1),
                     angles(retained,profile,mask).mean(1),angles(x,shifted,mask).mean(1),
                     angles(x,profile,mask,center=False).mean(1),
                     angles(x,np.roll(profile,1,axis=0),mask).mean(1),
                     main-(main.sum(1,keepdims=True)-main)/(n-1),response.mean(1),
                     angles(x,profile,indices(n,min(6,n))).mean(1),
                     (centered*abs(centered)).mean(1)),axis=-1)


def support_folds(K,old):
    """One device excluded entirely, all other probes excluded by position."""
    n=K.shape[1]//5
    require(K.shape==(6,5*n,5*n) and (old==0 or 5<=old<n-1),"Wrong support blocks")
    ix=np.arange(5*n).reshape(n,5)
    for absent in range(n):
        present=np.arange(n)!=absent
        count=old-int(absent<old)
        for f in range(5):
            training=np.delete(ix[present],f,axis=1).ravel()
            te=ix[:,f]
            models=band_span.fit(K[:,training][:,:,training],4)
            z=partial_identity.responses(models,K[:,te][:,:,training],K[:,te,te])
            yield z,models,count,present,absent


def trials(K,old,measure):
    """For each absent transmitter, compare its winning rival to genuine names on the same gallery."""
    positive=[]
    negative=[]
    for z,models,count,present,absent in support_folds(K,old):
        data=measure(z,precision(models),count)
        positive.append(data[present,np.arange(z.shape[2])])
        winning=z[absent].mean(0)
        negative.append(data[absent,winning==winning.max()].mean(0))
    return np.concatenate(positive),np.stack(negative)


def calibrate(K,old):
    a,b=trials(K,old,scores)
    cut=.5*(a.mean(0)+b.mean(0))
    scale=np.sqrt(.5*(a.var(0)+b.var(0))+1.e-10)
    return np.stack((cut,scale)),dict(true_mean=a.mean(0).tolist(),foreign_mean=b.mean(0).tolist(),
                 gap=((a.mean(0)-b.mean(0))/scale).tolist(),trials=[len(a),len(b)])


def policies(old,claim,rescue,extra):
    n=claim.shape[1]
    birth=(np.arange(n)>=old)&(old>0)
    masks=np.stack((birth,np.ones(n,dtype=bool),np.arange(n)<old),axis=-1)
    a=claim[:,:,None,None]+masks[:,:,None]*np.tanh(.5*extra[:,:,None,:])
    return np.maximum(a,np.tanh(.5*rescue[:,:,None,None])).reshape(len(claim),n,-1)


def update(history,controls,extra,*,modes=MODES):
    old=0 if history is None else history.shape[1]
    count=len(modes)*len(POLICIES)
    require(controls.shape==(*extra.shape[:2],len(REFERENCE)) and
            extra.shape[2]==len(modes) and np.isfinite(extra).all() and np.isfinite(controls).all(),
            "Wrong blind evidence")
    gate=policies(old,controls[:,:,REFERENCE.index("tangent_link")],
                  controls[:,:,REFERENCE.index("clipped")],extra)
    if old:
        require(history.shape==(len(gate),old,len(REFERENCE)+len(modes)+count) and old<gate.shape[1],"Wrong prefix")
        gate[:,:old]=np.minimum(gate[:,:old],history[:,:,-count:])
    return np.concatenate((controls,extra,gate),axis=2)


def baseline(names,sizes,name,frames,*,registered_space,space):
    """Original two-evidence rule. No anchor calibration or specific recovery module required."""
    require(space and space==registered_space and len(sizes)>0 and sizes[-1]==len(names)
            and len(set(names))==len(names) and sizes[0]>0 and np.all(np.diff(sizes)>0),
            "Incompatible registration history")
    j=names.index(name)
    margins=[]
    for n,frame in zip(sizes,frames,strict=True):
        if j<n:
            _,claim,rescue=frame
            require(claim.shape==rescue.shape==(n,) and np.isfinite([claim[j],rescue[j]]).all(),
                    "Invalid nomination scores")
            margins.append(float(max(claim[j],np.tanh(.5*rescue[j]))))
    value=min(margins)
    return dict(candidate=name,margin=value,accepted=value>=0,output=name if value>=0 else None)


class Bank:
    """Per-frontend calibration. Every prefix receives the same map and no query data."""
    version=SPACE
    shape=(2,len(MODES))
    rules=RULES
    use_precision=True
    fit=staticmethod(calibrate)

    @staticmethod
    def geometry(models):
        return precision(models)

    @staticmethod
    def geometry_shape(n):
        return 6,n,n

    @staticmethod
    def evidence(z,p,old,cut):
        return (scores(z,p,old)-cut[0])/cut[1]

    def __init__(self):
        self.ids=self.names=()
        self.sizes=[]
        self.cuts=[]
        self.pi=[]
        self.space=None

    def register(self,K,names,ids,*,space):
        old,n=len(self.names),len(names)
        require(space and self.space in (None,space) and tuple(names[:old])==self.names
                and tuple(ids[:5*old])==self.ids and old<n and len(set(names))==n
                and len(set(ids))==len(ids)==5*n and K.shape==(6,5*n,5*n)
                and np.isfinite(K).all(),"Unmatched kernel enrollment")
        cut,info=self.fit(K,old)
        pi=self.geometry(band_span.fit(K,5)) if self.use_precision else None
        self.pi.append(pi)
        self.sizes.append(n)
        self.cuts.append(cut)
        self.space=space
        self.names,self.ids=tuple(names),tuple(ids)
        return info

    def save(self,file):
        with file.open("xb") as f:
            np.savez(f,version=self.version,space=self.space,names=self.names,ids=self.ids,
                     cuts=np.stack(self.cuts),sizes=self.sizes,
                     **{f"pi_{n}":p for n,p in zip(self.sizes,self.pi,strict=True) if p is not None})

    @classmethod
    def load(cls,file,names,ids,sizes,*,space):
        out=cls()
        with np.load(file,allow_pickle=False) as f:
            cuts=f["cuts"]
            require(str(f["version"])==cls.version and str(f["space"])==space
                    and tuple(f["names"])==tuple(names) and tuple(f["ids"])==tuple(ids)
                    and list(f["sizes"])==list(sizes) and sizes[-1]==len(names)
                    and cuts.shape==(len(sizes),*cls.shape)
                    and (cuts[:,1]>0).all() and np.isfinite(cuts).all(),"Stale anchor rules")
            for n in sizes:
                if not cls.use_precision:
                    out.pi.append(None)
                    continue
                p=f[f"pi_{n}"]
                require(p.shape==cls.geometry_shape(n) and np.isfinite(p).all(),"Wrong precision matrix")
                out.pi.append(p)
        out.names,out.ids=tuple(names),tuple(ids)
        out.cuts,out.sizes,out.space=list(cuts),list(sizes),space
        return out

    def verify(self,name,frames,*,space,arm=PRIMARY):
        """One (six-field response, candidate evidence, membership evidence) per prefix."""
        if arm==BASELINE:
            return baseline(self.names,self.sizes,name,frames,registered_space=self.space,space=space)
        require(space==self.space and arm in self.rules,"Wrong frontend or anchor policy")
        j=self.names.index(name)
        old=0
        result=[]
        for n,p,cut,frame in zip(self.sizes,self.pi,self.cuts,frames,strict=True):
            if j<n:
                z,claim,rescue=frame
                require(z.shape==(6,n) and claim.shape==rescue.shape==(n,),"Invalid nomination frame")
                extra=self.evidence(z[None],p,old,cut)
                local=policies(old,claim[None],rescue[None],extra)
                result.append(float(local[0,j,self.rules.index(arm)]))
            old=n
        require(np.isfinite(result).all(),"Nonfinite anchor decision")
        value=min(result)
        return dict(candidate=name,margin=value,accepted=value>=0,output=name if value>=0 else None)

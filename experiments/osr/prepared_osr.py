"""Prepared single-packet OSR. All cached arrays depend on the enrollment only."""
import numpy as np
from experiments.pamf_phase2_practical.io import require
from . import aligned_anchors as paired, branch_correlation as branch, six_response as six
from . import partial_identity as partial, band_span as band, phase_anchor as phase
from . import local_activation as patch, transient_verifier as transient
from . import excluded_verifier as excluded, repeatability_verifier as repeated
from . import shot_spread_verifier as shot

LOCKED="locked_clipped"
OUT="review_direct_out"
TRANSIENT=transient.PRIMARY


def features(x):
    """Factor the six support kernels into their fixed input coordinates."""
    spectral,local,anchor=six.blocks(x)
    windows=tuple(tuple(band.windows(part)) for part in (spectral[:,-4:-2],spectral[:,-2:]))
    return windows,(partial.latent(spectral),patch.vectors(local,0,5),patch.vectors(local,5,17),
                    *phase.vectors(anchor))


def kernels(q,prepared):
    (bands,views),(ref_bands,ref_views)=features(q),prepared
    cross,diag=0.,0.
    for group,bank_group in zip(bands,ref_bands,strict=True):
        for a,b in zip(group,bank_group,strict=True):
            z=a.transpose(1,0,2)@b.conj().transpose(1,2,0)
            cross+=.25*np.mean(np.abs(z)**4,axis=0)
            diag+=.25*np.mean(np.square(np.abs(a)).sum(2)**4,axis=1)
    others=[(x@y.T,(x*x).sum(1)) for x,y in zip(views,ref_views,strict=True)]
    return tuple(np.stack(z) for z in zip((cross,diag),*others,strict=True))


def materialized_bytes(arrays):
    if isinstance(arrays,(tuple,list)):
        return sum(map(materialized_bytes,arrays))
    return arrays.nbytes


def claim_shift(cross,gram,cut,j,y):
    """R176's conditional variance evidence and R180's current-only correction."""
    n=gram.shape[-1]//5
    other=excluded.reference(cross,gram,j,excluded.weights(cut)[:1])[0][:,0]
    scales=cut[10:15].ravel()[:8].reshape(2,4)[:,0].copy()
    scales[1]+=cut[16,0]
    out=shot.spread_lr(y-other+cut[41,0],scales,n,5)
    keep=np.arange(n*5)//5!=j
    z=(cross[:,:,keep]-gram[:,keep,:][:,:,keep].mean(1)[:,None]).reshape(2,-1,n-1,5)
    ratio=repeated.ratio(z.mean(0))[:,2]
    coef=cut[42:].reshape(9,8)[0]
    return out,coef[2]*ratio+coef[7]


class Prepared:
    """One immutable prefix and one rule. Rebuild after every registration or frontend change."""
    def __init__(self,ref,bank=None,*,space,arm=LOCKED):
        require(arm in (LOCKED,OUT,TRANSIENT) and
                (space,ref.space) in ((paired.INPUT,paired.current.SPACE),
                                      (paired.parent.SPACE,paired.historical.SPACE)),
                "Unexpected rule or feature space")
        self.ref,self.space,self.arm=ref,space,arm
        self.names,self.ids=tuple(ref.names),tuple(ref.ids)
        self.sizes=tuple(len(b.names) for b,_ in ref.stages)
        require(self.sizes and self.sizes[-1]==len(self.names)
                and len(self.ids)==5*len(self.names),"Missing registration")
        self.latest=ref.stages[-1][0].gate
        require(tuple(self.latest.counts)==self.sizes,"Unaligned support order")
        for i,(b,_) in enumerate(ref.stages):
            n=self.sizes[i]
            require(tuple(b.names)==self.names[:n] and tuple(b.ids)==self.ids[:5*n]
                    and tuple(b.gate.counts)==self.sizes[:i+1]
                    and np.array_equal(b.gate.x,self.latest.x[:n])
                    and np.array_equal(b.gate.params["table"],self.latest.params["table"]),
                    "Expected immutable support prefixes")
        self.coordinates=features(self.latest.bank)
        self.extra_bytes=materialized_bytes(self.coordinates)
        self.bank=bank
        if arm!=LOCKED:
            require(isinstance(bank,transient.Bank) and bank.space==ref.space
                    and self.names==bank.names and self.ids==bank.ids and tuple(bank.sizes)==self.sizes,
                    "Wrong transient state")
            self.raw=shot.packed(self.latest.bank[:,:16])
            self.gram=self.raw@self.raw.swapaxes(1,2)
            self.extra_bytes+=self.raw.nbytes+self.gram.nbytes

    def _frames(self,x,fields,start):
        # Operations on individual supports are prefix independent. Reapply all
        # stage-specific calibration and history using only columns in that prefix.
        short,_=paired.split(fields)
        y=paired.prev.cond.witness(short)
        cross,diag=kernels(x,self.coordinates)
        quartet,center=self.latest.comparison(x[:,:branch.spectral.DEPTH].copy())
        responses=branch.unfold(x).astype(float)
        witnesses={}
        for i,(b,model) in enumerate(self.ref.stages):
            n=self.sizes[i]
            g=b.gate
            witnesses[n]=branch.similarities(responses,self.latest.centers[:n])
            if start>=n:
                continue
            prior,h,_=g.replay(quartet[:,:n],((center[:,:m]+g.params[f"shift_{m}"][1],witnesses[m])
                                               for m in g.counts))
            kernel=cross[:,:,:5*n]
            z=partial.responses(g.models,kernel,diag)
            state=g.combine(prior,h,z)
            extra=g.constraints.scores(kernel,diag)
            claim=b.table(state,np.concatenate((z,extra),axis=1))[:,:,2]
            signal=model.fit.score(kernel.mean(0),y)
            t=(signal[:,:,1]-model.cut[1])/model.scale[1]
            rescue=paired.prev.scores(signal,z,model.extra)[:,:,paired.prev.DELETIONS.index("clipped")]
            yield i,z,claim+np.tanh(.5*t),np.tanh(.5*rescue)

    def locked_scores(self,features,fields,*,space):
        """All candidates of the locked rule with the same prefix minimum as verify()."""
        require(space==self.space and self.arm==LOCKED and tuple(self.ref.names)==self.names
                and tuple(self.ref.ids)==self.ids and features.shape==(len(fields),paired.parent.DEPTH,320)
                and np.isfinite(features).all(),"Wrong locked state or feature coordinates")
        last=None
        for _,_,claim,rescue in self._frames(features,fields,0):
            margins=np.maximum(claim,rescue)
            if last is not None:
                old=last.shape[1]
                margins[:,:old]=np.minimum(last,margins[:,:old])
            last=margins
        require(last is not None and np.isfinite(last).all(),"Missing or nonfinite locked scores")
        return last

    def all_scores(self,features,fields,*,space):
        """Blind scores for all names on a fixed prefix. No cross-probe statistics."""
        require(space==self.space and self.arm==TRANSIENT and tuple(self.ref.names)==self.names
                and tuple(self.ref.ids)==self.ids and self.bank.names==self.names and self.bank.ids==self.ids
                and features.shape==(len(fields),paired.parent.DEPTH,320)
                and np.isfinite(features).all(),"Wrong comparison state")
        cross=shot.packed(features[:,:16])@self.raw.swapaxes(1,2)
        old=0
        for i,z,c,r in self._frames(features,fields,0):
            n=self.sizes[i]
            cut=self.bank.cuts[i]
            a,b=cross[:,:,:5*n],self.gram[:,:5*n,:5*n]
            y=shot.measurements(a,b,5)[0][:,:,0]
            local=[claim_shift(a,b,cut,j,y[:,j]) for j in range(n)]
            out,delta=np.stack(local,axis=-1)
            locked=np.maximum(c,r)
            live=np.maximum(c+.5*out,r)
            selected=np.maximum(c+.5*(out+delta),r)
            anchor=live.copy()
            if old:
                lr=self.bank.evidence(z,None,old,cut)[:,:,2]
                h=shot.scale.integrated(lr,cut[9,0],1.,4.)
                gate=np.minimum(c,np.tanh(.5*(h+out-np.log(n))))
                locked[:,:old]=np.minimum(last_locked,locked[:,:old])
                anchor[:,:old]=np.minimum(live[:,:old],np.maximum(last_out,gate[:,:old]))
            last_locked,last_out,old=locked,anchor,n
        result=np.stack((locked,anchor,anchor+(selected-live)),axis=2)
        require(np.isfinite(result).all(),"Nonfinite OSR scores")
        return result

    def verify(self,feature,fields,name,*,space):
        require(space==self.space and tuple(self.ref.names)==self.names and tuple(self.ref.ids)==self.ids
                and name in self.names and feature.shape==(paired.parent.DEPTH,320)
                and np.isfinite(feature).all(),"Stale state, wrong candidate or bad feature")
        j=self.names.index(name)
        value=None
        if self.arm!=LOCKED:
            require(self.bank.names==self.names and self.bank.ids==self.ids,"Registration changed")
            cross=shot.packed(feature[None,:16])@self.raw.swapaxes(1,2)
        for i,z,c,r in self._frames(feature[None],fields[None],j):
            claim,rescue=c[0],r[0]
            if self.arm==LOCKED:
                live=max(claim[j],rescue[j])
                value=live if value is None else min(value,live)
                continue
            n=self.sizes[i]
            cut=self.bank.cuts[i]
            a,b=cross[:,:,:5*n],self.gram[:,:5*n,:5*n]
            out,delta=claim_shift(a,b,cut,j,shot.measurements(a,b,5)[0][:,j,0])
            out,delta=out[0],delta[0]
            live=max(claim[j]+.5*out,rescue[j])
            if value is None:
                value=live
            else:
                lr=self.bank.evidence(z,None,self.sizes[i-1],cut)[:,:,2]
                h=shot.scale.integrated(lr,cut[9,0],1.,4.)[0,j]
                gate=min(claim[j],np.tanh(.5*(h+out-np.log(n))))
                value=min(live,max(value,gate))
            if self.arm==TRANSIENT and n==len(self.names):
                augmented=max(claim[j]+.5*(out+delta),rescue[j])
                value+=augmented-live
        require(value is not None and np.isfinite(value),"No finite OSR decision")
        return dict(candidate=name,margin=float(value),accepted=bool(value>=0),
                    output=name if value>=0 else None)

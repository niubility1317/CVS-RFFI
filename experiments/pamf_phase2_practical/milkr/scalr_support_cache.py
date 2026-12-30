"""Support-only projections for the single-packet R114/R117 readout.

No IQ from outside the immutable registration is saved by this module.
"""
from dataclasses import dataclass

import numpy as np

from . import scalr_rephase as phase, scalr_spectral as spectral, scalr_wave as wave
from . import scalr_subband as band, scalr_incremental as ridge
from .scalr_paired_metric import revise, angle_kernel, similarity
from .scalr_pool_steer import add_evidence
from .scalr_continuity import contest
from .scalr_transfer import physical_folds
from .scalr_corroboration import rerank, preserve, maxima
from .scalr_spectral_domain import refine
from .scalr_background import standardized, compete


def basis(x, *, full=False):
    views=band.windows(x)
    values=tuple(views) if full else (next(views),)
    return tuple(v.conj().swapaxes(1,2) for v in values)


def cross(z,columns):
    return (np.abs(next(band.windows(z))@columns[0])**4).mean(0)


def auxiliary(op,x,raw,columns):
    """R88 matched and old-only phase terms. Return the phase for reuse in both PAMF paths."""
    u,z=phase.transform(x,phase.parent.Profile(op.delays,op.window),op.lags,op.template)
    g=phase.kernels(u,op.phase,raw,cross(z,columns),op.width)
    ev=band.normalize(wave.evidence(g,op.coef,op.bias))
    plain,white=2*ev.mean(0)
    return g.mean(0),.75*plain+.25*white,u


@dataclass(frozen=True)
class Deletions:
    columns: np.ndarray
    weight: np.ndarray
    bias: np.ndarray

    @classmethod
    def prepare(cls,head,committee):
        if head.version!=committee.version:
            raise ValueError('Mismatched support deletion models')
        ids=np.stack([tr for tr,_ in physical_folds(head.y,head.ids)])
        vectors=head.banks['joint'].vectors
        if any(not np.array_equal(m.vectors,vectors[col])
               for m,col in zip(committee.models,ids,strict=True)):
            raise ValueError('Different support columns in a deletion model')
        return cls(ids,np.stack([m.weight for m in committee.models]),
                   np.stack([m.bias for m in committee.models]))

    def score(self,affinity,head):
        # Take identical support columns in all folds, retaining the original linear and RBF kernels.
        kernels=np.stack((affinity,np.exp(-np.maximum(2.-2*affinity,0.))),axis=1)
        values=np.moveaxis(kernels[...,self.columns],-2,0)@self.weight+self.bias[:,:,:,None,:]
        values=values.transpose(0,3,4,1,2).reshape(len(self.columns),affinity.shape[1],len(head.names),12)
        return (values-values.mean(2,keepdims=True))@head.coef


@dataclass(frozen=True)
class ParallelHead:
    """Collect the coefficients of each shared kernel before the packet arrives."""
    groups: tuple
    offset: np.ndarray
    prior_weight: float

    @classmethod
    def build(cls,head):
        ref=head.reference
        n=ref.count
        groups={}
        const=np.zeros(2*n)
        weight,bias=head.coefficients['whiten']
        linear=weight-weight.mean(1,keepdims=True)
        const[n:]=bias-bias.mean()+1/n
        weights=ref.weights.reshape(-1,2)
        for e,(a,b) in zip(ref.experts,weights,strict=True):
            key=(e.spec[:2],e.tau)
            if key not in groups:
                groups[key]=(e.spec,e.tau,np.zeros_like(e.alpha))
            dest=groups[key][2]
            low,high=e.alpha[:,:n],e.alpha[:,n:]
            dest[:,:n]+=a*low+b*high
            dest[:,n:]+=b*(high-low)+(a+b)*linear
            low,high=e.intercept[..., :n].ravel(),e.intercept[..., n:].ravel()
            const[:n]+=a*low+b*high
            const[n:]+=b*(high-low)
        return cls(tuple(groups.values()),const,float(weights[:,1].sum()))

    def scores(self,ref,values,features):
        z=np.broadcast_to(self.offset,(len(features['teacher_probs']),len(self.offset))).copy()
        for spec,tau,op in self.groups:
            z+=ridge._pair(values,ref.views,spec,tau)[0]@op
        prior=self.prior_weight*ridge._prior(features['teacher_probs'],ref.gate,ref.count)
        return dict(reference=z[:,:ref.count]+prior,whiten=z[:,ref.count:]+prior)


@dataclass(frozen=True)
class Registered:
    columns: tuple
    corrected: tuple
    support: tuple
    aligned: tuple
    branches: tuple

    @classmethod
    def build(cls,model):
        pair=model.previous.pair
        raw=pair.raw
        transfer=model.previous.previous.previous.previous.previous.parent
        enrolled=transfer.enrolled
        if not all(np.array_equal(a,b) for a,b in zip(enrolled,model.support,strict=True)):
            raise ValueError('The enrolled PAMF and physical records differ')
        sequences=[]
        for bank in (raw,pair.restored):
            drop=tuple(None if i==0 else Deletions.prepare(h,bank.policies[i])
                       for i,h in enumerate(bank.methods))
            heads=tuple(ParallelHead.build(h.anchor.core.head) for h in bank.methods)
            sequences.append((drop,heads))
        corrected=tuple(tuple(basis(c.aligned) for c in state.changes[:2]) for state in raw.frontiers[1:])
        return cls(basis(raw.waves[-1].support,full=True),corrected,basis(enrolled[0]),
                   basis(transfer.spaces['joint'].compensated),tuple(sequences))

    @property
    def nbytes(self):
        def arrays(v):
            if isinstance(v,np.ndarray):
                return v.nbytes
            if isinstance(v,tuple):
                return sum(map(arrays,v))
            if isinstance(v,(Deletions,ParallelHead)):
                return sum(map(arrays,vars(v).values()))
            return 0
        return sum(map(arrays,vars(self).values()))

    def physical(self,bank,x):
        """Project the current packet, while keeping every historical prefix separate."""
        g=np.stack([(np.abs(a@b)**4).mean(0)
                    for a,b in zip(band.windows(x),self.columns,strict=True)])
        w=wave.kernels(x,bank.waves[-1].support)
        source=spectral.views(x)
        out=[]
        for i,(h,op,support) in enumerate(zip(bank.methods,bank.frontiers,bank.waves,strict=True)):
            n=len(h.y)
            local=g[:,:,:n]
            v=wave.evidence(local,op.weights[:2,:2],op.bias[:2,:2])
            adjusted=(.75*band.normalize(v[:,0])+.25*band.normalize(v[:,1])).mean(0)
            v=wave.evidence(w[:,:,:n],support.weights[:,:3],support.bias[:,:3])
            plain,_,joint=(v/support.scale[:,:3,None,None]).mean(0)
            period,term=op.mappings[0].scores(x,local[0])
            row=(adjusted,.5*(plain+joint),period,term)
            if i:
                cols=self.corrected[i-1]
                a,pooled,u=auxiliary(op.changes[0],x,local[0],cols[0])
                b,anchor,_=auxiliary(op.changes[1],x,local[0],cols[1])
                spectra=op.spectral
                value=wave.evidence(spectral.gram(source,spectra.basis),spectra.weights[:,:2],spectra.bias[:,:2])
                extra=(value/spectra.scale[:,:2,None,None]).mean(1).mean(0)
                ratio=abs(u[:,None]-op.changes[0].phase[None,:])/op.changes[0].width
                row+=extra,w[:,:,:n].mean(0),local,.5*(a+b),pooled,anchor,1+ratio**2
            out.append(row)
        return out

    def transfer(self,continuity,x,r,p,s,t,cut):
        """R99 and R101 consume the same transformed packet and the same physical matches."""
        steering=continuity.previous
        tr=steering.parent
        z,a,b=tr.enrolled
        op=tr.spaces['joint']
        raw,rec=similarity(r,a),similarity(p,b)
        packet=next(band.windows(x))
        local=(np.abs(packet@self.support[0])**4).mean(0)
        physical=wave.kernels(x,z).sum(0)+local
        u,aligned=phase.transform(x,phase.parent.Profile(op.delays,op.window),op.lags,op.template)
        aux=cross(aligned,self.aligned)
        g=(physical+aux)*.25+angle_kernel(u,op.phase_train,op.width)
        corrected=op.aligned_metric.evidence(aux)
        combined=op.pair_metric.evidence((g+.5*(raw+rec))/3)
        direct=op.direct_metric.evidence((g+raw)/3)
        angle=steering.spaces['joint'].evidence(x)
        def best(k):
            return k.reshape(len(x),-1,5).max(2)
        near=best(local)
        def predict(base,early,full,metric,match):
            initial=add_evidence(revise(base,corrected,full,near),angle)
            return contest(initial,early,near,metric,best(match),full,cut)[-1]
        original=continuity.original.evidence(raw)
        recovered=continuity.restored.evidence(rec)
        native=predict(s,s,direct,original,raw)
        joint=predict(.5*(s+t),t,combined,recovered,rec)
        paired=.5*(raw+rec)
        records=local,local*(.5+.5*paired),local*(.5+.5*raw)
        evidence=dict(recovered_cosine=recovered,distance=np.sqrt((2-2*combined).clip(min=0.)))
        return native,joint,angle,evidence,(records,packet)


def matching(model,full,native,inputs):
    """Keep only the fields consumed by the R114/R117 single-packet interface."""
    records,packet=inputs
    local,paired,original=maxima(records)
    cut=model.previous.cut
    sub,a,b=standardized(records,full.shape[1],model.stats['full'])
    peak,white,_=model.filters['full'].match(packet)
    def branch(scores,match,scaled):
        free=rerank(scores,local,match,scale=.5)
        guarded=preserve(scores,free,cut)
        final=refine(compete(guarded,free,white,scaled,cut),peak)
        return final,guarded,free
    mixed,guarded,free=branch(full,paired,a)
    direct=branch(native,original,b)[0]
    values=dict(subband_peak=local,paired_match=paired,direct_match=original,
                subband_z=sub,paired_z=a,direct_z=b,guarded_scores=guarded,
                whitened_peak=peak,whitened_z=white,background_scores=compete(guarded,free,sub,a,cut))
    return dict(spectral_domain=mixed,sd_direct=direct),values

"""R78. Renew old and novel rankings, using separate native PAMF and phase evidence."""
from dataclasses import dataclass,fields
import numpy as np

from . import scalr_concord as cc, scalr_prism as prism, scalr_neighbor as near, scalr_revisit as revisit

ex,core,band,loc=cc.ex,cc.core,cc.band,cc.loc
NAMES=('renew_old','renew_rank','renew_gate','renew_off','renew_anchor','renew')
ACCORD=('accord_guard','accord_new','accord_pair','accord_off','accord_anchor','accord')
RECONCILE=('reconcile_rank','reconcile_credit','reconcile_delta','reconcile_off','reconcile_anchor','reconcile')
CONTRAST=('contrast_rank','contrast_gate','contrast_mean','contrast_off','contrast_anchor','contrast')
DISTANCES=(*ex.DISTANCES,'native')
ALIGN=('align_rank','align_gate','align_guard','align_off','align_anchor','align')
CONTRAST_DISTANCES=(*DISTANCES,'simplex')
NEIGHBOR_DISTANCES=(*CONTRAST_DISTANCES,'joint_neighbor')


def simplex(op,cross,white):
    """Keep the physical residual and use equal-norm orthogonal label targets."""
    z=cross@op.projection@op.ridge
    squared=white**2+(z*z).sum(1,keepdims=True)+2.-2.*np.sqrt(2.)*z
    return np.sqrt(np.maximum(squared,0.))


def center_off(K):
    """U-center with zero diagonal so self-pairs do not dominate K=4 training."""
    n=K.shape[-1]
    z=K.copy()
    i=np.arange(n)
    z[...,i,i]=0.
    sums=z.sum(-1,keepdims=True)
    z-=(sums+sums.swapaxes(-2,-1))/(n-2)-sums.sum(-2,keepdims=True)/((n-1)*(n-2))
    z[...,i,i]=0.
    return z.reshape(-1,n*n)

def reliability(G,y):
    """Redundancy-penalized alignment, clipped and shrunk halfway to uniform."""
    v=center_off(G)
    v/=np.linalg.norm(v,axis=1,keepdims=True).clip(min=1e-12)
    t=center_off((y[:,None]==y[None]).astype(float))
    alpha=(v@t.T).ravel()/np.linalg.norm(t)
    w=np.linalg.solve(v@v.T+np.eye(len(v)),alpha).clip(min=0)
    total=w.sum()
    w=w/total if total>0 else np.full(len(w),1/len(w))
    return alpha,.5*w+.5/len(w)


@dataclass
class Bank(cc.Bank):
    native_weights: np.ndarray

    @classmethod
    def fit(cls,h,bank):
        base=cc.Bank.fit(h,bank)
        blocks=prism.pamf(h.features)
        g=loc.affinity(blocks,blocks)
        _,w=reliability(g,h.y)
        native=ex.Geometry.fit(np.tensordot(w,g,axes=1),h.y,embedding_weight=2.)
        return cls(**{**vars(base),'spaces':(*base.spaces,native)},native_weights=w)

    def payload(self):
        return dict(super().payload(),native_weights=self.native_weights)

    @classmethod
    def load(cls,file,h):
        base=cc.Bank.load(file,h)
        with np.load(file,allow_pickle=False) as data:
            native=ex.Geometry(**{f.name:data['spaces_2_'+f.name] for f in fields(ex.Geometry)})
            return cls(**{**vars(base),'spaces':(*base.spaces,native)},native_weights=data['native_weights'])


def residual_blocks(f):
    """Compare two frozen raw projections of the same seven PAMF blocks."""
    base=prism.pamf({k[5:]:v for k,v in f.items() if k.startswith('BASE_')})
    diff=prism.pamf(f)-base
    return diff/np.linalg.norm(diff,axis=-1,keepdims=True).clip(min=1e-10)


def residual_scores(x,h):
    y=h.y
    labels=np.eye(len(h.names))[y]
    response=loc.affinity(x,residual_blocks(h.features))@(labels/labels.sum(0))
    return response.mean(0),response[-1]


def refine(out,k,initial,mixed,current,native,winner,aux,response,name):
    """One bounded history shift, then break unresolved ties within novel groups."""
    avg,pa=response
    if name!='contrast_rank':
        i=np.arange(len(out))
        p=out[:,:k].argmax(1)
        q=k+out[:,k:].argmax(1)
        full,detail=band.normalize(avg),band.normalize(pa)
        chosen=detail.argmax(1)
        active=((chosen==p)|(chosen==q))&((chosen==winner)|(chosen==aux)|(chosen==native.argmin(1)))
        def pair(score):
            return np.tanh(score[i,p]-score[i,q])
        shift=pair(full) if name=='contrast_mean' else np.where(active,pair(detail),pair(full))
        out[:,:k]+=.5*shift[:,None]
    if name!='contrast_gate':
        for lo,hi in ((initial,k),(k,out.shape[1])):
            if lo==hi:
                continue
            group=out[:,lo:hi]
            extra=band.normalize(avg[:,lo:hi])
            a=native[:,lo:hi].argmin(1)
            b=mixed[:,lo:hi].argmax(1)
            c=current[:,lo:hi].argmax(1)
            t=extra.argmax(1)
            active=(a!=b)&(a!=c)&((t==a)|(t==b)|(t==c))
            group[:]=loc.center(group+extra*active[:,None])+group.max(1,keepdims=True)
    return out


def align_labels(out,k,initial,mixed,current,coordinates,name):
    """Calibrate across batches before refining each group with its peak fixed."""
    z,d=coordinates
    if name!='align_rank':
        i=np.arange(len(out))
        p=out[:,:k].argmax(1)
        q=k+out[:,k:].argmax(1)
        win=z.argmax(1)
        # A previous arrival has no frozen-head column. For an original incumbent
        # use this view only if it disagrees with the instantaneous classifier.
        eligible=(p>=initial)|(win!=current.argmax(1))
        if name=='align_guard':
            eligible&=(p>=initial)|(win==p)
        active=eligible&((win==p)|(win==q))
        normalized=band.normalize(z)
        adjustment=np.tanh(normalized[i,p]-normalized[i,q])
        out[:,:k]+=(active*adjustment)[:,None]
    if name!='align_gate':
        for lo,hi in ((0,initial),(initial,k),(k,out.shape[1])):
            if lo==hi or (lo==0 and name=='align_off'):
                continue
            section=slice(lo,hi)
            group=out[:,section]
            closest=d[:,section].argmin(1)
            active=(closest==current[:,section].argmax(1))&(closest==mixed[:,section].argmax(1))
            evidence=band.normalize(z[:,section])*active[:,None]
            group[:]=loc.center(group+evidence)+group.max(1,keepdims=True)
    return out


def advance(previous,base,prior,updated,local,phase,joint,teacher,pooled,anchor,dist,native,name,*,response=None):
    contrast=name in CONTRAST
    align=name in ALIGN
    reconcile=contrast or align or name in RECONCILE
    confirm=reconcile or name in ACCORD
    if name not in NAMES and not confirm:
        raise ValueError('Unknown cohort renewal rule')
    if name in ('renew_anchor','accord_anchor','reconcile_anchor','contrast_anchor','align_anchor'):
        pooled=anchor
    args=(previous,base,prior,updated,local,phase,joint,teacher)
    mixed=.5*(pooled+anchor)
    if name in ('renew_off','accord_off'):
        out=core.advance(*args,mixed,correct_old=False)
    else:
        out=cc.advance(*args,pooled,anchor,dist,'concord_rank')
    k,initial=previous.shape[1],base.shape[1]
    current=updated+phase.mean(0)+joint
    if name not in ('renew_off','renew_gate','accord_off'):
        old=out[:,:initial]
        primary=base+pooled[:,:initial]
        combined=primary+anchor[:,:initial]
        if confirm and name!='accord_new':
            # An additive winner must be nominated by a one-map decision or by the prototype.
            nominee=combined.argmax(1)
            valid=(nominee==primary.argmax(1)) | (nominee==(base+anchor[:,:initial]).argmax(1))
            if name!='accord_pair':
                valid |= nominee==dist[-1][:,:initial].argmin(1)
            combined=np.where(valid[:,None],combined,primary)
        if reconcile:
            # Compare only two original identities. The source head has no columns for arrivals.
            idx=np.arange(len(base))
            original=base.argmax(1)
            proposal=combined.argmax(1)
            veto=(teacher[idx,original]>teacher[idx,proposal]) & (current[:,:initial].argmax(1)!=proposal)
            combined=np.where(veto[:,None],base,combined)
            if name in ('reconcile_off','contrast_off','align_off'):
                combined=base
        old[:]=loc.center(combined)+old.max(1,keepdims=True)
    if name not in ('renew_old','renew_gate'):
        # Only refresh ranks within each new cohort, preserving both group peaks.
        for lo,hi in ((initial,k),(k,out.shape[1])):
            if lo==hi:
                continue
            group=out[:,lo:hi]
            vote=band.normalize(-native[:,lo:hi]**2)
            agree=vote.argmax(1)==mixed[:,lo:hi].argmax(1)
            extra=vote*agree[:,None]
            if confirm and name!='accord_guard':
                # Only use current evidence when the usual PAMF + phase decision abstains.
                now=band.normalize(current[:,lo:hi])
                alternate=(~agree)&(vote.argmax(1)==now.argmax(1))
                extra+=now*alternate[:,None]
            group[:]=loc.center(group+extra)+group.max(1,keepdims=True)
    metric=band.normalize(-dist[-1]**2)
    winner=metric.argmax(1)
    aux=mixed.argmax(1)
    p=out[:,:k].argmax(1)
    q=k+out[:,k:].argmax(1)
    i=np.arange(len(out))
    ready=(winner==dist[1].argmin(1)) & (winner!=aux)
    bias=ready*np.tanh(metric[i,p]-metric[i,q])
    if name not in ('renew_old','renew_rank'):
        # On agreement use the confidence of the corresponding unmodified decision.
        bias+=np.tanh(loc._margin(previous))*((winner==p)&(aux==p))
        bias-=np.tanh(loc._margin(current[:,k:]))*((winner==q)&(aux==q))
    if reconcile and name!='reconcile_rank':
        # Extra credit uses the confidence of the corrected decision, never that of the displaced identity.
        revised=(p<initial)&(p!=original)&(winner==p)&(aux==p)
        bias+=np.tanh(loc._margin(out[:,:initial]))*revised
        if name!='reconcile_credit':
            # When rank correction was vetoed, keep the signed cross-group evidence.
            # The R74 disagreement term and this contrast are mutually exclusive.
            keep=veto&(p==original)&(~ready)
            signal=pooled-anchor if name=='reconcile_delta' else pooled
            bias+=np.tanh(signal[i,p]-signal[i,q])*keep
    out[:,:k]+=bias[:,None]
    if align:
        return align_labels(out,k,initial,mixed,current,response,name)
    if contrast:
        return refine(out,k,initial,mixed,current,native,winner,aux,response,name)
    return out


def infer(chain,states,f,*,controls=False,only=None,diagnostics=None,primary='renew'):
    if controls:
        raise ValueError('Use matched reference predictions')
    x=core.wave.project(f['observed_iq'])
    family={'renew':NAMES,'accord':ACCORD,'reconcile':RECONCILE,'contrast':CONTRAST,'align':ALIGN,'neighbor':near.NAMES,'revisit':revisit.NAMES}[primary]
    keys=family if only is None else (only,)
    features=prism.pamf(f)
    residual=residual_blocks(f) if primary=='contrast' else None
    for j,(updated,_,local,distance,z,_,cross) in enumerate(band.stages(chain,states,f)):
        banks,op=states[j]
        ph,joint=op.mappings[0].scores(x,cross[0])
        current=updated+ph.mean(0)+joint
        if not j:
            base,prior=current,updated.argmax(1)
            result={key:base for key in keys}
            if len(chain)>1:
                continue
        parts=[] if primary=='revisit' and j else None
        a,_,pooled=ex.auxiliary(op.changes[0],x,cross[0],parts=parts)
        b,_,anchor=ex.auxiliary(op.changes[1],x,cross[0],parts=parts)
        common=cc.context_kernel(f,chain[j].features,x,banks[0].support,cross)
        space_cross=.25*(common+.5*(a+b))
        dist=op.spaces[0].distances(space_cross)
        latent=loc.affinity(features,prism.pamf(chain[j].features))
        similarities=np.tensordot(op.native_weights,latent,axes=1)
        native=op.spaces[2].distances(similarities)[-1]
        if primary in ('neighbor','revisit'):
            y=chain[j].y
            physical,matched=near.match(cross[0],similarities,y)
            if j:
                phase_all=near.conditioned(op.changes[0],x,similarities,y)
                if any(key in ('neighbor_anchor','neighbor_static','revisit_anchor') for key in keys):
                    phase_old=near.conditioned(op.changes[1],x,similarities,y)
        if j:
            response=residual_scores(residual,chain[j]) if residual is not None else None
            if primary in ('align','neighbor','revisit'):
                op0=op.spaces[0]
                response=space_cross@op0.projection@op0.ridge,simplex(op0,space_cross,dist[1])
            for key in keys:
                local_key=key.replace('revisit','neighbor') if primary=='revisit' else key
                use,extra=dist,response
                if key in ('renew_anchor','accord_anchor','reconcile_anchor','contrast_anchor','align_anchor','neighbor_anchor','revisit_anchor'):
                    fixed=op.spaces[1]
                    cross_old=.25*(common+b)
                    use=fixed.distances(cross_old)
                    if key in ('align_anchor','neighbor_anchor','revisit_anchor'):
                        extra=cross_old@fixed.projection@fixed.ridge,simplex(fixed,cross_old,use[1])
                parent=key
                if primary in ('neighbor','revisit'):
                    parent={'neighbor_anchor':'align_anchor','neighbor_off':'align_off'}.get(local_key,'align')
                result[key]=advance(result[key],base,prior,updated,local,ph,joint,f['teacher_probs'],
                                    pooled,anchor,use,native,parent,response=extra)
                if primary in ('neighbor','revisit'):
                    phase=phase_old if key in ('neighbor_anchor','neighbor_static','revisit_anchor') else phase_all
                    mixed=anchor if local_key=='neighbor_anchor' else .5*(pooled+anchor)
                    mode=local_key if primary=='neighbor' or key in ('revisit_off','revisit_anchor') else 'neighbor'
                    k=len(chain[j-1].names)
                    near.update(result[key],k,base.shape[1],mixed,current,native,extra[0],(physical,matched,phase),mode)
                    if primary=='revisit':
                        revisit.update(result[key],k,base.shape[1],anchor,parts,key)
    if only is None:
        result[primary+'_start']=result[primary] if j else base+pooled
    h=chain[-1]
    nearest=np.stack([distance[:,h.y==i].min(1) for i in range(len(h.names))],1)
    if diagnostics is not None:
        parts=[nearest[None],dist,native[None]]
        if primary in ('contrast','align','neighbor','revisit'):
            parts.append(simplex(op.spaces[0],space_cross,dist[1])[None])
        if primary in ('neighbor','revisit'):
            parts.append(np.sqrt(np.maximum(2.-2.*matched,0.))[None])
        diagnostics.append(np.concatenate(parts).astype(np.float32))
    return result,nearest,current,z,dist,native


def predict_one(chain,states,mapped,*,correct_old=True,primary='renew'):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    key=primary if correct_old else primary+'_off'
    diagnostics=[] if primary in ('contrast','align','neighbor','revisit') else None
    result,near,raw,z,dist,native=infer(chain,states,mapped,only=key,primary=primary,diagnostics=diagnostics)
    data=ex.single_result(chain,states,result[key],near,raw,z,dist,correct_old,
                          'four_view_whitened_ridge_v1')
    data.update(native_distances=native[0],native_weights=states[-1][1].native_weights.copy())
    if diagnostics is not None:
        d=diagnostics[0][CONTRAST_DISTANCES.index('simplex'),0]
        win=result[key][0].argmax()
        rival=int(np.argmin(np.where(np.arange(len(d))==win,np.inf,d)))
        space=states[-1][1].spaces[0]
        delta=space.prototypes[win]-space.prototypes[rival]
        white_sq=space.separation[win,rival]**2-delta@delta
        data.update(simplex_distances=d,simplex_rival=chain[-1].names[rival],
                    simplex_gap=float(d[rival]-d[win]),simplex_separation=float(np.sqrt(4.+max(0.,white_sq))))
        if primary in ('neighbor','revisit'):
            distance=diagnostics[0][-1,0]
            other=int(np.argmin(np.where(np.arange(len(distance))==win,np.inf,distance)))
            data.update(neighbor_distances=distance,neighbor_rival=chain[-1].names[other],
                        neighbor_gap=float(distance[other]-distance[win]))
    return data

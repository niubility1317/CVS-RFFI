"""Share early class residuals and/or centroids across unequal enrollment blocks.

Each block keeps its original phase, first-stage classifier, calibration
and chronological prefixes. The five/ten protocol keeps the first five originals.
"""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from . import scalr_rephase as phase
from .scalr_arrival_budget import Arrivals, first_blocks, inputs_for
from .scalr_continuity import contest
from .scalr_paired_metric import angle_kernel, matrices, revise, similarity, subband, views
from .scalr_pool_steer import add_evidence
from .scalr_stacking import apply
from .scalr_trust import combine


ARMS = ('raw','pagr','base','base_direct','base_scatter','base_centers','base_both',
        'new_direct','new_more','joint_scatter','joint_centers','joint_direct','joint_paired')
MODES = ('scatter','centers','both')
ALL_MODES = (*MODES,'new_data','old_data')


def block_indices(counts, index):
    if not len(counts) or not np.isin(counts,(5,10,20)).all() or index not in range(max(2,int(counts.max())//5)):
        raise ValueError('Unknown five-packet block')
    if np.any((counts>5)&(counts<5*(index+1))):
        raise ValueError('Incomplete block within a pooled device')
    return first_blocks(counts)+np.repeat((counts>5)*5*index,5)


def directions(gram, counts, index, *, separate=False):
    """Three projections. A fixed five-per-class origin separates the two interventions."""
    n,c=int(counts.sum()),len(counts)
    y=np.repeat(np.arange(c),counts)
    block=block_indices(counts,index)
    if gram.shape!=(n,n):
        raise ValueError('Kernel is from another enrollment')
    membership=np.eye(c)[y]
    local=np.zeros_like(membership)
    local[block]=membership[block]/5
    pooled=membership/counts
    origin=local.mean(1)
    # Old scatter uses only the current block. The new scatter gives each
    # device four effective residual degrees of freedom, irrespective of K.
    small=(np.eye(n)[block]-local[:,y[block]].T)
    large=(np.eye(n)-membership@pooled.T)*np.sqrt(4/(counts[y]-1))[:,None]

    def project(r,centers):
        scatter=r@gram@r.T
        tau=.1*np.trace(scatter)/(4*c)
        if not np.isfinite(tau) or tau<=1.e-13:
            raise ValueError('Invalid registered scatter')
        u=centers-origin[:,None]
        w=u-r.T@solve(scatter+tau*np.eye(len(r)),r@(gram@u),assume_a='pos')
        norm=np.sqrt(np.einsum('ij,ij->j',u,gram@w).clip(1.e-12))
        return w/norm

    terms=[project(large,local),project(small,pooled),project(large,pooled)]
    if separate:
        # Vary precisely which devices provide the extra copies in the early
        # estimate. Each of the other classes retains its own five records.
        for chosen in (np.arange(c)>=6,np.arange(c)<6):
            r=np.concatenate((large[chosen[y]],small[~chosen[y[block]]]))
            terms.append(project(r,np.where(chosen[None,:],pooled,local)))
    w=np.stack(terms)
    # Query norms are positive scalars and cancel in normalize and argmax.
    return w, (origin@gram)@w


def align(x, op):
    return phase.transform(x,phase.parent.Profile(op.delays,op.window),op.lags,op.template)


def kernels(q,bank,aligned,times,op):
    x,r,p=q
    u,z=align(x,op)
    aux=subband(z,aligned)[0]
    physical,raw,paired,local=matrices(x,r,p,bank)
    restored=similarity(p,bank[2])
    g=(physical+aux)*.25+angle_kernel(u,times,op.width)
    return (aux,(g+raw)/3,(g+paired)/3,raw,restored),local


@dataclass(frozen=True)
class Space:
    index: np.ndarray
    times: np.ndarray
    aligned: np.ndarray
    projections: tuple

    @classmethod
    def fit(cls, steering, bank, counts, index, *, separate=False):
        op=steering.parent.spaces['joint']
        u,z=align(bank[0],op)
        keys,_=kernels(bank,bank,z,u,op)
        ix=block_indices(counts,index)
        if not all(np.array_equal(x[ix],a) for x,a in zip(bank,steering.parent.enrolled,strict=True)):
            raise ValueError('Mismatched five-packet block')
        return cls(ix,u,z,tuple(directions(k,counts,index,separate=separate) for k in keys))

    def predict(self, bank, packet, model, row, a, b, modes):
        memory=model.registration.previous
        stack=memory.previous
        trust=stack.previous
        steering=trust.previous.previous
        op=steering.parent.spaces['joint']
        raw,rec=row[:2]
        s,t=raw[-1],rec[-1]
        previous=(raw[-2],rec[-2])
        angle=steering.spaces['joint'].evidence(packet[0])
        keys,local=kernels(packet,bank,self.aligned,self.times,op)

        def best(z):
            return z[:,self.index].reshape(len(s),-1,5).max(2)

        near=best(local)
        x,y=best(keys[3]),best(keys[4])
        output={}
        for mode in modes:
            i=ALL_MODES.index(mode)
            corrected,direct,paired,original,recovered=(
                k@w[i]-bias[i] for k,(w,bias) in zip(keys,self.projections,strict=True))

            def classify(base,early,full,cosine,neighbors):
                initial=add_evidence(revise(base,corrected,full,near),angle)
                return contest(initial,early,near,cosine,neighbors,full,memory.cut)[-1]

            native=classify(s,s,direct,original,x)
            joint=classify(.5*(s+t),t,paired,recovered,y)
            mixed=combine(native,joint,trust.weight)
            fitted=apply(mixed,stack.weight,s,t)
            straight=apply(native,stack.direct,s)
            pred,_=memory.evaluate(a,b,fitted,straight,joint,native,previous_pair=previous)
            output[mode]=(raw,rec,pred)
        return output


@dataclass(frozen=True)
class Joint(Arrivals):
    spaces: tuple
    metric_support: tuple

    @classmethod
    def extend(cls, previous, names, inputs, labels, ids, rule, sid):
        state=Arrivals.extend(previous,names,inputs,labels,ids,rule,sid)
        spaces=[]
        bank=()
        if previous is not None:
            # Use the actual R99 feature coordinates. Wave.support was normalized
            # once before Transfer.support, whereas the gallery starts with raw IQ.
            sides=[]
            for model in state.models:
                trust=model.registration.previous.previous.previous
                sides.append(trust.previous.previous)
            counts=state.gallery.counts
            slots=[]
            for i,steering in enumerate(sides):
                ix=block_indices(counts,i)
                if tuple(np.asarray(state.ids)[ix])!=tuple(steering.parent.base.raw.methods[-1].ids):
                    raise ValueError('Wrong physical ID in the early metric')
                slots.append(ix)
            order=np.argsort(np.r_[slots[0],slots[1][30:]])
            bank=tuple(np.concatenate((x,y[30:]))[order] for x,y in
                       zip(*(side.parent.enrolled for side in sides),strict=True))
            spaces=[Space.fit(side,bank,counts,i) for i,side in enumerate(sides)]
        return cls(state.first,state.second,state.ids,state.gallery,state.models,tuple(spaces),bank)

    @property
    def primary(self):
        return self

    def evaluate(self,a,b,*,controls=True,anchor=False):
        packet=views(a,b)
        rows=tuple(m.prefix_batch(a,b) for m in self.models)
        support=self.metric_support

        def decide(parts,first=False):
            source,vote=inputs_for(parts)
            gallery=self.first.combined if first else self.gallery
            return gallery.predict(packet,source,self.cut,vote)

        source,_=inputs_for(rows)
        out=dict(raw=source['raw'],pagr=source['pagr'])
        if controls or anchor or not self.spaces:
            ref=decide(rows)
            out.update(new_more=ref['pooled'],new_direct=ref['pooled_direct'])
        if controls or not self.spaces:
            base=decide(rows[:1],True)
            out.update(base=base['pooled'],base_direct=base['pooled_direct'])
        if not self.spaces:
            out.update(joint_direct=out['new_direct'],joint_paired=out['new_more'])
            return {key:out.get(key,out['new_more']) for key in ARMS}
        modes=MODES if controls else ('both',)
        updates=[space.predict(support,packet,model,row,a,b,modes)
                 for space,model,row in zip(self.spaces,self.models,rows,strict=True)]
        for mode in modes:
            parts=tuple(u[mode] for u in updates)
            result=decide(parts)
            if controls:
                out['base_'+mode]=decide(parts[:1],True)['pooled']
            if mode=='both':
                out.update(joint_paired=result['pooled'],joint_direct=result['pooled_direct'])
            else:
                out['joint_'+mode]=result['pooled']
        return out

    def predict_one(self,a,b):
        if any(len(q['observed_iq'])!=1 for q in (a,b)):
            raise ValueError('Expected one physical packet')
        data=self.evaluate(a,b,controls=False)
        result=self.first.packet_result(dict(data,pooled=data['joint_paired'],pooled_direct=data['joint_direct']))
        result['coordinate_version']='aligned/joint-residual/'+self.first.sid+'/O5N10'
        return result

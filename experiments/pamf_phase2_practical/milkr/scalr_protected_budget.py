"""Balanced ten/twenty-shot extension: share early evidence but freeze the R120 group decision."""
from dataclasses import dataclass

import numpy as np

from .scalr_anchored_rank import transport
from .scalr_arrival_budget import inputs_for
from .scalr_joint_residual import ALL_MODES, Space, block_indices
from .scalr_paired_metric import views
from .scalr_shared_budget import PreparedBudget, SharedBudget


ARMS=('raw','pagr','pooled_direct','pooled','free_direct','free_paired',
      'share_old','share_new','share_scatter','share_centers','rank_direct','rank_paired')


def interleave(parts):
    """Put contiguous disjoint five-record blocks in device-major order."""
    first=parts[0]
    if len(first)%5 or not all(x.shape==first.shape for x in parts):
        raise ValueError('Inconsistent block sizes')
    return np.concatenate([x.reshape(-1,5,*x.shape[1:]) for x in parts],axis=1).reshape(
                           len(first)*len(parts),*first.shape[1:])


@dataclass(frozen=True)
class ProtectedBudget:
    registration: SharedBudget
    base: PreparedBudget
    bank: tuple
    spaces: tuple

    @classmethod
    def prepare(cls,state):
        if state.k not in (10,20):
            raise ValueError('Need two or four complete five-record blocks')
        base=PreparedBudget.prepare(state)
        if state.previous is None:
            return cls(state,base,(),())
        counts=np.full(len(state.names),state.k)
        parts=[]
        for i,model in enumerate(base.blocks):
            trust=model.registration.previous.previous.previous
            steering=trust.previous.previous
            ids=steering.parent.base.raw.methods[-1].ids
            if tuple(np.asarray(state.ids)[block_indices(counts,i)])!=tuple(ids):
                raise ValueError('Registered columns do not match the current physical roster')
            parts.append(steering)
        bank=tuple(interleave(items) for items in zip(*(p.parent.enrolled for p in parts),strict=True))
        spaces=tuple(Space.fit(p,bank,counts,i,separate=True) for i,p in enumerate(parts))
        return cls(state,base,bank,spaces)

    @classmethod
    def load(cls,folder,n,split_ids):
        return cls.prepare(SharedBudget.load(folder,n,split_ids))

    def evaluate(self,a,b,*,controls=True):
        rows=tuple(m.prefix_batch(a,b) for m in self.base.blocks)
        size=len(self.registration.names)
        cut=len(self.registration.previous.names) if self.registration.previous else 0
        count=len(a['observed_iq'])
        records=tuple(np.concatenate([v[3][0][i].reshape(count,size,5) for v in rows],
                                     axis=2).reshape(count,-1) for i in range(3))
        matched=(records,rows[0][3][1])

        def predict(items):
            source,vote=inputs_for(items)
            scores=self.base.gallery.predict(None,source,cut,vote,matched=matched)
            return dict(scores,raw=source['raw'],pagr=source['pagr'])

        base=predict(rows)
        anchor=base['pooled']
        out={k:base[k] for k in ('raw','pagr','pooled','pooled_direct')}
        if not self.spaces:
            out.update(free_direct=base['pooled_direct'],rank_direct=base['pooled_direct'])
            return {k:out.get(k,anchor) for k in ARMS}

        q=views(a,b)
        modes=ALL_MODES if controls else ('both',)
        updates=[s.predict(self.bank,q,m,row,a,b,modes) for s,m,row in
                 zip(self.spaces,self.base.blocks,rows,strict=True)]
        labels={'new_data':'share_new','old_data':'share_old',
                'scatter':'share_scatter','centers':'share_centers'}
        for mode in modes:
            values=predict(tuple(change[mode] for change in updates))
            pooled=values['pooled']
            if mode=='both':
                d=values['pooled_direct']
                out.update(free_paired=pooled,free_direct=d,rank_paired=transport(anchor,pooled,[(6,size)]),
                           rank_direct=transport(out['pooled_direct'],d,[(6,size)]))
            else:
                out[labels[mode]]=transport(anchor,pooled,[(6,size)])
        if controls:
            for key in ('rank_paired','rank_direct',*labels.values()):
                ref=base['pooled_direct'] if key=='rank_direct' else anchor
                if not (np.array_equal(out[key][:,:6],ref[:,:6]) and
                        np.array_equal(np.sort(out[key][:,6:],axis=1),np.sort(ref[:,6:],axis=1))):
                    raise ValueError('Protected group scores changed')
        return out

    def predict_one(self,a,b):
        if any(len(v['observed_iq'])!=1 for v in (a,b)):
            raise ValueError('Expected one observed packet')
        results=self.evaluate(a,b,controls=False)
        result=self.registration.packet_result(dict(results,pooled=results['rank_paired'],
                                                    pooled_direct=results['rank_direct']))
        result.update(anchor_scores=results['pooled'][0],evidence_scores=results['free_paired'][0],
                      coordinate_version=f'aligned/protected/{self.registration.sid}/K{self.registration.k}')
        return result

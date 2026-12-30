"""Reuse shared within-device geometry without moving the old/new decision."""
import numpy as np

from .scalr_joint_residual import Joint


ARMS=('raw','pagr','new_direct','new_more','joint_direct','joint_paired',
      'joint_scatter','joint_centers','keep_scatter','keep_centers','keep_old',
      'keep_both','keep_cohorts','keep_direct','keep_paired')


def transport(anchor, evidence, ranges):
    """Keep the score multiset for each group. At a cross-group top tie keep the anchor."""
    if anchor.ndim!=2 or anchor.shape!=evidence.shape or anchor.shape[1]<6:
        raise ValueError('Both sources must follow the same roster')
    shifted=anchor.copy()
    for left,right in ranges:
        if not 0<=left<=right<=anchor.shape[1]:
            raise ValueError('Invalid cohort')
        if right-left<2:
            continue
        base=anchor[:,left:right]
        proposed=evidence[:,left:right]
        # Do not create a tie-breaking preference for a particular registration slot.
        # Where the new ranking ties, retain the original preference inside the tie.
        original=np.argsort(-base,axis=1,kind='stable')
        ranks=np.argsort(-np.take_along_axis(proposed,original,axis=1),axis=1,kind='stable')
        order=np.take_along_axis(original,ranks,axis=1)
        np.put_along_axis(shifted[:,left:right],order,np.take_along_axis(base,original,axis=1),axis=1)
    tie=(anchor==anchor.max(1,keepdims=True)).sum(1)>1
    shifted[tie]=anchor[tie]
    return shifted


class Anchored(Joint):
    def evaluate(self,a,b,*,controls=True):
        data=super().evaluate(a,b,controls=controls,anchor=True)
        x,e=data['new_more'],data['joint_paired']
        size=x.shape[1]
        added=[(6,size)]
        data.update(keep_paired=transport(x,e,added),
                    keep_direct=transport(data['new_direct'],data['joint_direct'],added))
        if not controls:
            return data
        boundary=max(6,self.cut)
        data.update(keep_scatter=transport(x,data['joint_scatter'],added),
                    keep_centers=transport(x,data['joint_centers'],added),
                    keep_old=transport(x,e,[(0,6)]),
                    keep_both=transport(x,e,[(0,6),*added]),
                    keep_cohorts=transport(x,e,[(6,boundary),(boundary,size)]))
        for dst,src in [('keep_paired','new_more'),('keep_direct','new_direct')]:
            if (not np.array_equal(data[dst][:,:6],data[src][:,:6])
                    or not np.array_equal(np.sort(data[dst][:,6:],axis=1),np.sort(data[src][:,6:],axis=1))):
                raise ValueError('Anchored score or group membership moved')
        return {k:data[k] for k in ARMS}

    def predict_one(self,a,b):
        if any(len(q['observed_iq'])!=1 for q in (a,b)):
            raise ValueError('Expected one physical packet')
        data=self.evaluate(a,b,controls=False)
        result=self.first.packet_result(dict(data,pooled=data['keep_paired'],pooled_direct=data['keep_direct']))
        result.update(coordinate_version='aligned/anchored-rank/'+self.first.sid+'/O5N10',
                      anchor_scores=data['new_more'][0],evidence_scores=data['joint_paired'][0])
        return result

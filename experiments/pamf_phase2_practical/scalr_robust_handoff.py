"""Single-packet robust nomination using agreement on improvements over the R88 name."""
import numpy as np

from .scalr_verified_choice import packet_inputs, verified_routes


PROPOSE=('dominant','regret','average')
HOLD={'hold_'+key:('raw',key) for key in PROPOSE}
ARMS=('raw','orig_direct','originals','route_agreement','route_strict','route_selective',
      'hold_consensus','hold_paired','hold_direct',*PROPOSE,*HOLD,'strict_dominant')


def propose(names, raw, direct, paired):
    """Choose on SCALR evidence alone, prior to applying any verifier."""
    n=len(names)
    if (not n or len(set(names))!=n or raw.ndim!=1 or not np.issubdtype(raw.dtype,np.integer)
            or direct.shape!=paired.shape or direct.shape!=(len(raw),n) or
            (raw<0).any() or (raw>=n).any() or
            not np.isfinite(direct).all() or not np.isfinite(paired).all()):
        raise ValueError('Invalid scores or prior name')
    order=np.argsort(names)
    row=np.arange(len(raw))
    z=np.stack([direct,paired]).astype(float)
    s=(z-z.mean(2,keepdims=True))/z.std(2,keepdims=True).clip(1.e-12)
    gains=s-s[:,row,raw][:,:,None]
    worst=gains.min(0)
    def pick(x):
        return order[x[:,order].argmax(1)]
    # Keeping the reference is always a feasible decision with zero gain.
    robust=np.where(worst.max(1)>0,pick(worst),raw)
    regret=pick((s-s.max(2,keepdims=True)).min(0))
    return dict(dominant=robust,regret=regret,average=pick(s.mean(0)))


def policies(names,named,direct,paired,table,routes):
    result={k:(named[k],table[np.arange(len(table)),named[k]]) for k in ('raw','orig_direct','originals')}
    result.update(routes)
    result.update(verified_routes(named,table,routes))
    row=np.arange(len(table))
    raw,score=result['raw']
    candidates=propose(names,raw,direct,paired)
    for key,winner in candidates.items():
        other=table[row,winner]
        result[key]=(winner,other)
        result['hold_'+key]=(np.where((score>=0)&(other>=0),winner,raw),score)
    result['strict_dominant']=(candidates['dominant'],np.minimum(score,result['dominant'][1]))
    return {k:result[k] for k in ARMS}


def handoff(decision, verified, *, classes, split_id, policy='hold_dominant'):
    """Use one R117 packet and its fixed vector of per-name verifier scores."""
    if policy not in (*HOLD,'strict_dominant'):
        raise ValueError('Expected a confirmed or strict policy')
    names,table,named,routes=packet_inputs(decision,verified,classes,split_id)
    result=policies(names,named,np.asarray(decision['direct'])[None],np.asarray(decision['scores'])[None],
                    table,routes)
    proposed=result[HOLD[policy][1] if policy in HOLD else 'dominant'][0][0]
    choice,score=result[policy]
    j=int(choice[0])
    accepted=bool(score[0]>=0)
    return dict(accepted=accepted,identity=names[j] if accepted else None,candidate=names[j],
                reference=names[named['raw'][0]],proposed=names[proposed],policy=policy,
                membership_score=float(score[0]),identity_score=float(table[0,j]),
                switched=bool(accepted and j!=named['raw'][0]))

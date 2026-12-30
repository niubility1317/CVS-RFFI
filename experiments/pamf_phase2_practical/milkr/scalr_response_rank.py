"""C0 old-head familiarity from class-balanced ranks on newly authorized transmitters."""
import numpy as np

from .scalr_class_holdout import HeldOut, PANEL, initial


EXTRA=('rank_direct','rank_prior','rank_features','rank_peak',
       'rank_pooled','rank_strict','rank_positive','rank_paired')
ARMS=(*PANEL,*EXTRA)


def first_stage(raw, restored):
    result=initial(raw, restored)
    result.update({k:result['risk_direct' if k in ('rank_direct','rank_features') else 'risk_paired']
                   for k in EXTRA})
    return result


def expected_factor(prob):
    """A single representative of each identity. Marginalize all choices without sampling."""
    batch,n=prob.shape
    dist=np.zeros((batch,n+1))
    dist[:,0]=1.
    for j in range(n):
        p=prob[:,j,None]
        # Probability that exactly r reference devices exceed this packet.
        dist[:,1:j+2]=dist[:,1:j+2]*(1.-p)+dist[:,:j+1]*p
        dist[:,:1]*=1.-p
    weights=np.arange(1,n+2,dtype=float)**(-.5)
    return dist@(weights/weights.mean())


def familiarity(reference, value):
    """Higher old-head concentration relative to the new-device background favors old names."""
    if (reference.ndim!=2 or not np.isfinite(reference).all() or min(reference.shape)<1
            or value.ndim!=1 or not np.isfinite(value).all()):
        raise ValueError('Invalid reference blocks or per-packet score')
    q=value[:,None,None]
    higher=(reference[None]>q).mean(2)
    ties=(reference[None]==q).mean(2)
    out=expected_factor(higher)
    active=ties.any(1)
    if active.any():
        # Conditional on the test tie breaker u, each tie beats it with probability u.
        # The resulting polynomial has degree at most the number of tied devices.
        degree=int((ties[active]>0).sum(1).max())
        u,w=np.polynomial.legendre.leggauss((degree+2)//2)
        out[active]=sum(.5*mass*expected_factor(higher[active]+.5*(point+1)*ties[active])
                        for point,mass in zip(u,w,strict=True))
    return np.log(out)


def adjust(scores, amount):
    result=scores.copy()
    result[:,:6]+=amount[:,None]
    return result


class ResponseRank(HeldOut):
    primary='rank_paired'
    direct_key='rank_direct'
    version='response_rank'

    def evaluate(self,a,b):
        out=super().evaluate(a,b)
        us,vs=self.records[3:5]
        u,v=a['teacher_probs'],b['teacher_probs']
        def agree(p,q):
            return (p.astype(float)*q).sum(1)
        base=agree(us,us)
        joint=agree(us,vs)
        value=agree(u,v)
        # Each device contributes five authorized supports, without accessing the old six.
        left=familiarity(base.reshape(-1,5),agree(u,u))
        right=familiarity(joint.reshape(-1,5),value)
        single=familiarity(joint[:,None],value)
        peak=familiarity(vs.max(1).reshape(-1,5),v.max(1))
        out.update(rank_direct=adjust(out['risk_direct'],left),
                   rank_prior=adjust(out['risk_prior'],right),
                   rank_features=adjust(out['risk_features'],left),
                   rank_peak=adjust(out['risk_paired'],peak),
                   rank_pooled=adjust(out['risk_paired'],single),
                   rank_strict=adjust(out['risk_strict'],right),
                   rank_positive=adjust(out['risk_paired'],np.maximum(0.,right)),
                   rank_paired=adjust(out['risk_paired'],right))
        return out

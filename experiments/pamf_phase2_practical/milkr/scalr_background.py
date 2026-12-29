"""Per-support calibration against each other enrolled identity. No inference-set moments."""
from dataclasses import dataclass
import numpy as np

from .scalr_corroboration import Guarded, products, preserve, rerank
from .scalr_paired_metric import Transfer
from .scalr_subband import normalize


def estimate(records,y,donors):
    """Support i gets one best-match score per other device, not one per other packet."""
    y = np.asarray(y)
    n = len(donors)
    if n<3 or len(y)%n or not np.array_equal(y,np.repeat(np.arange(n),len(y)//n)):
        raise ValueError('Nonuniform class order')
    eligible = (y[:,None]!=np.arange(n))&np.asarray(donors,dtype=bool)[None,:]
    count = eligible.sum(1)
    if np.any(count<2):
        raise ValueError('Need two or more other enrollment identities')
    scores = np.stack(records)
    if scores.shape!=(3,len(y),len(y)):
        raise ValueError('Missing enrolled matches')
    top = scores.reshape(3,len(y),n,-1).max(3)
    mu = (top*eligible).sum(2)/count
    sd = np.sqrt((((top-mu[:,:,None])**2)*eligible).sum(2)/count)
    return mu,sd.clip(min=1.e-8)


def standardized(records,n,stats):
    mu,sd = stats
    z = (np.stack(records)-mu[:,None,:])/sd[:,None,:]
    return z.reshape(3,z.shape[1],n,-1).max(3)


def compete(original,free,local_z,joint_z,cut,*,guard=True,recover=True,physical=.5):
    """Protect registered incumbents; reopen an arrival only with independent cohort evidence."""
    n = original.shape[1]
    if n==6:
        return original.copy()
    agree = joint_z.argmax(1)==free.argmax(1)
    base = np.where(agree[:,None],free,original)
    proof = physical*normalize(local_z)+(1.-physical)*normalize(joint_z)
    out = base.copy()
    v = base[:,6:]+.25*proof[:,6:]
    out[:,6:] = v-v.max(1,keepdims=True)+base[:,6:].max(1,keepdims=True)
    if guard:
        endorse = joint_z.argmax(1)==out.argmax(1)
        out = np.where(endorse[:,None],out,preserve(base,out,cut))
    if recover:
        alt = base+.125*proof
        choice = alt.argmax(1)
        use = (base.argmax(1)>=6)&(choice<6)&(choice==proof.argmax(1))
        out[use] = alt[use]
    tied = original[:,:6].max(1)==original[:,6:].max(1)
    out[tied] = original[tied]
    return out


def profiles(records,y,n):
    k = np.arange(n)
    fit = lambda mask:estimate(records,y,mask)
    out = dict(full=fit(k<n),initial=fit(k<6))
    for i in (0,1):
        part = (k<6)&(k%2!=i)
        out['before'+str(i)] = fit(part)
        out['after'+str(i)] = fit(part|(k>=6))
    return out


@dataclass(frozen=True)
class Background(Guarded):
    stats: dict
    primary, direct_key, policy = 'background','bg_direct','background109'

    @classmethod
    def fit(cls,previous):
        bank = Transfer.support(previous.pair)
        h = previous.pair.raw.methods[-1]
        m = profiles(products(bank,bank),h.y,len(h.names))
        return cls(previous,bank,m)

    def from_products(self,full,native,records):
        scores,aux = super().from_products(full,native,records)
        n = full.shape[1]
        cut = self.previous.cut
        def z(key):
            return standardized(records,n,self.stats[key])
        local,joint,raw = z('full')
        def combine(w,z,**opts):
            return compete(scores['guarded'],scores['guard_free'],w,z,cut,**opts)
        control = rerank(native,aux['subband_peak'],aux['direct_match'],scale=.5)
        scores.update(background=combine(local,joint),
                      bg_direct=compete(scores['guard_direct'],control,local,raw,cut),
                      bg_release=combine(local,joint,guard=False),
                      bg_no_return=combine(local,joint,recover=False),
                      bg_local=combine(local,joint,physical=1.),
                      bg_joint=combine(local,joint,physical=0.))
        for key in ('initial','before0','after0','before1','after1'):
            a,b,_ = z(key)
            scores['bg_initial' if key=='initial' else key] = combine(a,b)
        aux.update(subband_z=local,paired_z=joint,direct_z=raw,guarded_scores=scores['guarded'])
        return scores,aux

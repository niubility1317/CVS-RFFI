"""Re-rank arrivals using a physical witness and PAMF on the same support record."""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax

from .scalr_paired_metric import Transfer, labels, views, similarity
from .scalr_subband import gram, normalize


def rerank(scores, local, joint, *, scale=.25, cut=None, require_agreement=True):
    """Preserve the peak value in each participating group and every original score."""
    n = scores.shape[1]
    if local.shape!=scores.shape or joint.shape!=scores.shape:
        raise ValueError('Wrong roster for agreement')
    if n==6:
        return scores.copy()
    if cut is not None and not 6<=cut<n:
        raise ValueError('Wrong arrival boundary')
    intervals = [(6,n)] if cut in (None,6) else [(6,cut),(cut,n)]
    out = scores.copy()
    tied = scores[:,:6].max(1)==scores[:,6:].max(1)
    for begin,end in intervals:
        base = scores[:,begin:end]
        claim = joint[:,begin:end].argmax(1)
        active = (claim!=base.argmax(1))&~tied
        if require_agreement:
            active &= claim==local[:,begin:end].argmax(1)
        v = base+scale*normalize(joint[:,begin:end])
        adjusted = v-v.max(1,keepdims=True)+base.max(1,keepdims=True)
        out[active,begin:end] = adjusted[active]
    return out


def products(bank,observed):
    """Only entries from the same physical support can corroborate one another."""
    x,r,p = observed
    sub = gram(x,bank[0])[0]
    direct = similarity(r,bank[1])
    paired = .5*(direct+similarity(p,bank[2]))
    return sub,sub*(.5+.5*paired),sub*(.5+.5*direct)


def maxima(records,k=5):
    return tuple(v.reshape(len(v),-1,k).max(2) for v in records)


def witnesses(bank, y, a,b):
    """Peak of a per-record product. Never combine maxima from different supports."""
    if len(y)!=len(bank[0]) or not np.array_equal(y,np.repeat(np.arange(y.max()+1),5)):
        raise ValueError('Expected complete five-shot groups')
    return maxima(products(bank,views(a,b)))


@dataclass(frozen=True)
class Corroboration:
    primary, direct_key, policy = 'corroborate','cor_direct','corroborate106'
    previous: object
    support: tuple

    @classmethod
    def fit(cls,previous):
        return cls(previous,Transfer.support(previous.pair))

    def append(self,names,a,b,y,ids,version):
        return self.fit(self.previous.append(names,a,b,y,ids,version))

    def evaluate(self,a,b,full,native):
        h = self.previous.pair.raw.methods[-1]
        if len(h.names)!=full.shape[1] or not np.array_equal(h.y,np.repeat(np.arange(len(h.names)),5)):
            raise ValueError('Unmatched label table')
        return self.from_products(full,native,products(self.support,views(a,b)))

    def from_products(self,full,native,records):
        m,j,t = maxima(records)
        scores = dict(corroborate=rerank(full,m,j),cor_direct=rerank(native,m,t),
                      cor_strong=rerank(full,m,j,scale=.75),
                      cor_local=rerank(full,m,m),cor_blind=rerank(full,m,j,require_agreement=False),
                      cor_cohort=rerank(full,m,j,cut=self.previous.cut or None))
        return scores,dict(subband_peak=m,paired_match=j,direct_match=t)

    def predict_one(self,a,b):
        parent = self.previous.predict_one(a,b)
        scores,m = self.evaluate(a,b,parent['scores'][None],parent['direct'][None])
        s = scores[self.primary][0]
        prob = softmax(s)
        v = np.sort(s)
        return dict(parent,scores=s,direct=scores[self.direct_key][0],
                    parent_scores=parent['scores'],coordinate_version=parent['coordinate_version']+'/'+self.policy,
                    margin=float(v[-1]-v[-2]),entropy=float(-prob@np.log(prob.clip(1e-30))),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    **{k:v[0] for k,v in m.items()})

    def save(self,path):
        names,ids,y = labels(self.previous.pair)
        with path.open('xb') as f:
            np.savez_compressed(f,names=names,ids=ids,y=y,policy=self.policy,
                                version=self.previous.pair.raw.methods[-1].version)

    @classmethod
    def load(cls,path,previous):
        names,ids,y = labels(previous.pair)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or str(d['policy'])!=cls.policy
                    or str(d['version'])!=previous.pair.raw.methods[-1].version):
                raise ValueError('Incompatible witness state')
        return cls.fit(previous)


def preserve(scores, adjusted, cut):
    """A witness may refine an incumbent, but cannot move it into the newest cohort."""
    if cut in (0,6):
        return adjusted
    if not 6<cut<scores.shape[1] or scores.shape!=adjusted.shape:
        raise ValueError('Invalid chronological boundary')
    # Include cross-cohort ties in both checks so label tie order is immaterial.
    held = scores[:,6:cut].max(1)>=scores[:,cut:].max(1)
    moved = adjusted[:,6:cut].max(1)<=adjusted[:,cut:].max(1)
    return np.where((held&moved)[:,None],scores,adjusted)


def guarded(scores, local, joint, cut, *, scale=.5):
    return preserve(scores,rerank(scores,local,joint,scale=scale),cut)


class Guarded(Corroboration):
    primary, direct_key, policy = 'guarded','guard_direct','guarded107'

    def from_products(self,full,native,records):
        scores,details = super().from_products(full,native,records)
        local,joint,raw = [details[k] for k in ('subband_peak','paired_match','direct_match')]
        cut = self.previous.cut
        free = rerank(full,local,joint,scale=.5)
        scores.update(guarded=preserve(full,free,cut),guard_direct=guarded(native,local,raw,cut),
                      guard_low=preserve(full,scores['corroborate'],cut),
                      guard_high=preserve(full,scores['cor_strong'],cut),guard_free=free)
        return scores,details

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


def witnesses(bank, y, a,b):
    """Peak of a per-record product. Never combine maxima from different supports."""
    x,r,p = views(a,b)
    if len(y)!=len(bank[0]) or not np.array_equal(y,np.repeat(np.arange(y.max()+1),5)):
        raise ValueError('Expected complete five-shot groups')
    sub = gram(x,bank[0])[0]
    direct = similarity(r,bank[1])
    paired = .5*(direct+similarity(p,bank[2]))
    def peak(v):
        return v.reshape(len(x),-1,5).max(2)
    return peak(sub),peak(sub*(.5+.5*paired)),peak(sub*(.5+.5*direct))


@dataclass(frozen=True)
class Corroboration:
    previous: object
    support: tuple

    @classmethod
    def fit(cls,previous):
        return cls(previous,Transfer.support(previous.pair))

    def append(self,names,a,b,y,ids,version):
        return self.fit(self.previous.append(names,a,b,y,ids,version))

    def evaluate(self,a,b,full,native):
        h = self.previous.pair.raw.methods[-1]
        m,j,t = witnesses(self.support,h.y,a,b)
        if len(h.names)!=full.shape[1]:
            raise ValueError('Unmatched label table')
        scores = dict(corroborate=rerank(full,m,j),cor_direct=rerank(native,m,t),
                      cor_strong=rerank(full,m,j,scale=.75),
                      cor_local=rerank(full,m,m),cor_blind=rerank(full,m,j,require_agreement=False),
                      cor_cohort=rerank(full,m,j,cut=self.previous.cut or None))
        return scores,dict(subband_peak=m,paired_match=j,direct_match=t)

    def predict_one(self,a,b):
        parent = self.previous.predict_one(a,b)
        scores,m = self.evaluate(a,b,parent['scores'][None],parent['direct'][None])
        s = scores['corroborate'][0]
        prob = softmax(s)
        v = np.sort(s)
        return dict(parent,scores=s,direct=scores['cor_direct'][0],
                    parent_scores=parent['scores'],coordinate_version=parent['coordinate_version']+'/corroborate106',
                    margin=float(v[-1]-v[-2]),entropy=float(-prob@np.log(prob.clip(1e-30))),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    **{k:v[0] for k,v in m.items()})

    def save(self,path):
        names,ids,y = labels(self.previous.pair)
        with path.open('xb') as f:
            np.savez_compressed(f,names=names,ids=ids,y=y,policy='corroborate106',
                                version=self.previous.pair.raw.methods[-1].version)

    @classmethod
    def load(cls,path,previous):
        names,ids,y = labels(previous.pair)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or str(d['policy'])!='corroborate106'
                    or str(d['version'])!=previous.pair.raw.methods[-1].version):
                raise ValueError('Incompatible witness state')
        return cls.fit(previous)

"""R23: score physical support deletion sensitivity at the two competing identities."""
from dataclasses import dataclass
import numpy as np

from . import scalr_local as loc
from .scalr_transfer import physical_folds
from .scalr_cohort import rank_history

NAMES = ('vote_rank','vote_gap','vote_protect','resample')


def stability(samples, left, right):
    """Bounded signed contrast. Highly correlated folds do not provide a confidence interval."""
    i = np.arange(len(left))
    diff = samples[:,i,left]-samples[:,i,right]
    avg = diff.mean(0)
    var = (len(samples)-1)*diff.var(0)
    return avg/np.sqrt(avg*avg+var+1e-10)


@dataclass
class Committee:
    models: tuple
    version: str

    @classmethod
    def fit(cls,h):
        v = loc.blocks(h.features)
        models = tuple(loc.Local.fit(v[tr],h.y[tr],'joint')
                       for tr,_ in physical_folds(h.y,h.ids))
        return cls(models,h.version)

    def save(self,file):
        with open(file,'xb') as stream:
            np.savez_compressed(stream,version=self.version,weight=np.stack([m.weight for m in self.models]),
                                bias=np.stack([m.bias for m in self.models]))

    @classmethod
    def load(cls,file,h):
        with np.load(file,allow_pickle=False) as raw:
            if raw['version'].item()!=h.version:
                raise ValueError('Mismatched R20 support bank')
            a,b = raw['weight'],raw['bias']
        v = loc.blocks(h.features)
        models = tuple(loc.Local(v[tr],h.y[tr],w,bias,[]) for (tr,_),w,bias in
                       zip(physical_folds(h.y,h.ids),a,b,strict=True))
        return cls(models,h.version)

    def evaluate(self,v,h):
        if h.version!=self.version:
            raise ValueError('Mismatched coordinate version')
        return np.stack([m.predict(v)[0]@h.coef for m in self.models])


def adjust(base,prior,local,samples):
    cut = prior.shape[1]
    n = len(base)
    # Smooth only historical ranks when two views agree. Preserve both cohort peaks.
    pooled = rank_history(base,local,prior)
    rank = pooled.copy()
    for start,end in [(0,cut),(cut,base.shape[1])]:
        current = rank[:,start:end]
        winner = current.argmax(1)
        raw = samples[:,:,start:end]
        d = raw-raw[:,np.arange(n),winner][:,:,None]
        avg = d.mean(0)
        rank_delta = avg/np.sqrt(avg**2+(len(d)-1)*d.var(0)+1e-10)
        update = current+.35*rank_delta
        rank[:,start:end] = loc.center(update)+current.max(1,keepdims=True)
    def move(values,history):
        a = values[:,:cut].argmax(1)
        b = values[:,cut:].argmax(1)+cut
        z = stability(samples,a,b)
        # Stable added evidence can oppose a historical veto. An uncertain challenge
        # gets a bonus only when prior and current prefix agree on the same device.
        bonus = (prior.argmax(1)==a)*np.tanh(loc._margin(prior)/(.2 if cut==6 else 1.))
        direction = .35*z
        if history:
            direction += .25*bonus*(1.-np.abs(z))
        result = values.copy()
        result[:,:cut] += direction[:,None]
        return result,z
    vote_gap,_ = move(base,False)
    protect,_ = move(pooled,True)
    main,z = move(rank,True)
    return dict(vote_rank=rank,vote_gap=vote_gap,vote_protect=protect,resample=main),z


def infer(chain,committees,f):
    h = chain[-1]
    if len(chain)!=len(committees):
        raise ValueError('Missing registration stage')
    v = loc.blocks(f)
    outputs,distance,raw = loc.point(h,f,v)
    if len(chain)==1:
        return {a:outputs['local_joint'] for a in NAMES},distance,raw,None
    previous = loc.point(chain[-2],f,v)[0]['local_joint']
    values,z = adjust(outputs['local_joint'],previous,raw,committees[-1].evaluate(v,h))
    return values,distance,raw,z


def predict_one(chain,committees,mapped):
    if len(mapped['teacher_probs'])!=1:
        raise ValueError('Single observation required')
    result,distance,raw,z = infer(chain,committees,mapped)
    h = chain[-1]
    score = result['resample']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

"""R25: two-sided loss pressure from physical support trajectories."""
from dataclasses import dataclass
import numpy as np

from . import scalr_local as loc, scalr_resample as votes, scalr_cohort as held
from .scalr_transfer import physical_folds


NAMES = ('pressure_only', 'smooth_pressure', 'pressure_consensus', 'pressure')


def opportunities(scores, y, cut):
    i = np.arange(len(y))
    a = scores[:,:cut].argmax(1)
    b = scores[:,cut:].argmax(1)+cut
    gap = scores[i,a]-scores[i,b]
    # Only one contender can be correct. Neither-right pairs are irrelevant to a group shift.
    return (a==y)&(gap<0), (b==y)&(gap>=0), gap


def shrink(a,b,k):
    """Posterior mean of signed imbalance with symmetric K pseudo-observations."""
    return float((a-b)/(a+b+2*k)/np.sqrt(k))


@dataclass
class Pressure:
    stage: str
    hard: float
    soft: float
    old_missed: int
    new_missed: int
    valid: int

    @classmethod
    def fit(cls,chain):
        h = chain[-1]
        y,ids = h.y,np.array(h.ids)
        cut = len(chain[-2].names)
        out = np.empty((len(y),len(h.names)))
        for tr,te in physical_folds(y,ids):
            train = []
            start = 0
            for item in chain:
                end = len(item.names)
                ix = tr[(y[tr]>=start)&(y[tr]<end)]
                sub = held.inner_step(held.subset(h.features,ix),y[ix],ids[ix],h.fixed,train,
                                      shots=len(y)//len(h.names)-1)
                train.append(sub)
                start = end
            # R23 consumes only the current deleted models and the previous local scores.
            committee = votes.Committee.fit(train[-1])
            values = votes.infer(train,[None]*(len(train)-1)+[committee],held.subset(h.features,te))[0]
            out[te] = values['resample']
        o,n,diff = opportunities(out,y,cut)
        valid = (out.argmax(1)==y)|o|n
        weight = 1/(1+np.abs(diff))
        k = len(y)//len(h.names)
        return cls(h.version,shrink(o.sum(),n.sum(),k),shrink(o@weight,n@weight,k),
                   int(o.sum()),int(n.sum()),int(valid.sum()))

    def save(self,path):
        with open(path,'xb') as stream:
            np.savez(stream,**vars(self))

    @classmethod
    def load(cls,path,version):
        with np.load(path,allow_pickle=False) as raw:
            obj = cls(**{k:raw[k].item() for k in raw.files})
        if obj.stage!=version:
            raise ValueError('Pressure belongs to another support set')
        return obj


def infer(chain,committees,policies,f):
    values,distance,raw,z = votes.infer(chain,committees,f)
    score = values['resample']
    if len(chain)==1:
        return {a:score for a in NAMES},distance,raw,z
    cut = len(chain[-2].names)
    rule = policies[-1]
    if rule.stage!=chain[-1].version:
        raise ValueError('Wrong stage pressure')
    def shift(delta):
        result = score.copy()
        result[:,:cut] += np.broadcast_to(delta,(len(score),))[:,None]
        return result
    # Shrink toward no update when the proposed sign contradicts a stable local margin.
    confidence = np.where(rule.hard*z>=0,1.,1-z*z)
    local = .5*(rule.hard+rule.soft)
    return dict(pressure_only=shift(rule.hard),smooth_pressure=shift(rule.soft),
                pressure_consensus=shift(rule.hard*confidence),pressure=shift(local*confidence)),distance,raw,z


def predict_one(chain,committees,policies,mapped):
    if len(mapped['teacher_probs'])!=1 or len(chain)!=len(policies):
        raise ValueError('Single observation and matching history required')
    result,distance,raw,z = infer(chain,committees,policies,mapped)
    h = chain[-1]
    score = result['pressure']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

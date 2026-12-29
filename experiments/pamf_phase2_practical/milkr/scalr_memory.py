"""Consult the previous R88 prefix only on disputed, close arrival decisions."""
from dataclasses import dataclass
import numpy as np
from scipy.special import softmax

from .scalr_stacking import Stacking
from .scalr_subband import normalize
from .scalr_paired_metric import labels


def previous_scores(bank, view):
    from .scalr_renew import infer
    chain = bank.methods[:-1]
    models = zip(bank.waves[:-1],bank.policies[:-1],bank.corrections[:-1],strict=True)
    states = tuple(zip(models,bank.frontiers[:-1],strict=True))
    return infer(chain,states,view,only='neighbor',primary='neighbor')[0]['neighbor']


def contest(s,a,b,cut):
    if not 6<cut<s.shape[1]:
        raise ValueError("Missing historical arrival group")
    i = np.arange(len(s))
    incumbent = s[:,:cut].argmax(1)
    new = cut+s[:,cut:].argmax(1)
    gap = s[i,new]-s[i,incumbent]
    protected = (incumbent>=6)&~((a.argmax(1)==new)&(b.argmax(1)==new))
    return incumbent,gap,protected


def reclaim(s,case,v,w,*,strength=.125,both=False):
    h,gap,protect = case
    prior = ((v.argmax(1)==h)&(w.argmax(1)==h) if both else
             (normalize(v)+normalize(w)).argmax(1)==h)
    take = protect&prior&(gap>=0)&(gap<=strength)
    out = s.copy()
    out[np.flatnonzero(take),h[take]] += strength
    return out


@dataclass(frozen=True)
class Memory:
    previous: Stacking

    @property
    def pair(self):
        return self.previous.previous.previous.previous.parent.base

    @property
    def cut(self):
        chain = self.pair.raw.methods
        return len(chain[-2].names) if len(chain)>1 else 0

    def append(self,names,a,b,y,ids,version):
        return Memory(self.previous.append(names,a,b,y,ids,version))

    def evaluate(self,a,b,stack,direct,paired,native,*,previous_pair=None):
        base = dict(memory=stack,mem_direct=direct,mem_both=stack,mem_wide=stack)
        if self.cut<=6:
            return base,0
        first = contest(stack,direct,paired,self.cut)
        control = contest(direct,direct,native,self.cut)
        active = np.zeros(len(stack),bool)
        for (_,gap,gate),strength in ((first,.25),(control,.125)):
            active |= gate&(gap>=0)&(gap<=strength)
        count = int(active.sum())
        if count:
            def take(z):
                return {k:v[active] for k,v in z.items()}
            if previous_pair is None:
                v = previous_scores(self.pair.raw,take(a))
                w = previous_scores(self.pair.restored,take(b))
            else:
                v,w = (s[active] for s in previous_pair)
            rule = tuple(vv[active] for vv in first)
            aux = tuple(vv[active] for vv in control)
            updates = dict(memory=reclaim(stack[active],rule,v,w),
                           mem_both=reclaim(stack[active],rule,v,w,both=True),
                           mem_wide=reclaim(stack[active],rule,v,w,strength=.25),
                           mem_direct=reclaim(direct[active],aux,v,v))
            for k in base:
                base[k] = base[k].copy()
                base[k][active] = updates[k]
        return base,count

    def predict_one(self,a,b):
        out = self.previous.predict_one(a,b)
        result,count = self.evaluate(a,b,*[out[k][None] for k in
            ('scores','direct','paired_scores','native_scores')])
        s = result['memory'][0]
        p = softmax(s)
        v = np.sort(s)
        return dict(out,scores=s,direct=result['mem_direct'][0],parent_scores=out['scores'],
                    coordinate_version=out['coordinate_version']+'/memory104',
                    replayed=bool(count),margin=float(v[-1]-v[-2]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    entropy=float(-p@np.log(p.clip(1.e-30))))

    def save(self,path):
        names,ids,y = labels(self.pair)
        with path.open('xb') as f:
            np.savez_compressed(f,names=names,ids=ids,y=y,cut=self.cut,
                                version=self.pair.raw.methods[-1].version,policy='memory104')

    @classmethod
    def load(cls,path,previous):
        obj = cls(previous)
        names,ids,y = labels(obj.pair)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or int(d['cut'])!=obj.cut
                    or str(d['version'])!=obj.pair.raw.methods[-1].version or str(d['policy'])!='memory104'):
                raise ValueError('Incompatible history state')
        return obj

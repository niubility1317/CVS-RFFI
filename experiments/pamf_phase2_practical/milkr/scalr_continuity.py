"""R101: transfer recovered within-class residuals and regulate the last cohort."""
from dataclasses import dataclass, fields
import numpy as np

from .scalr_paired_metric import Metric, similarity, normalize, views, labels
from .scalr_subband import gram
from .scalr_pool_steer import Steering, add_evidence


def contest(base, early, local, cosine, neighbor, combined, cut, *, strength=.375):
    """All coordinates are scores of this packet, columns in enrollment order."""
    out = base+.125*normalize(cosine)
    proposed = out.copy()
    if not cut:
        return out,proposed,proposed.copy()
    count = out.shape[1]
    if not 6<=cut<count:
        raise ValueError("Invalid registration boundary")
    # A restored source win is challenged only by the highest scoring new
    # candidate when it independently matches a physical support record.
    added = 6+out[:,6:].argmax(1)
    disputed = (local.argmax(1)==added)&(early.argmax(1)<6)
    proposed[:,6:] += .25*disputed[:,None]
    # Protect the earlier arrivals only at weakly supported new challenges.
    past = proposed[:,:cut].argmax(1)
    recent = cut+proposed[:,cut:].argmax(1)
    protect = (past>=6)&(recent!=combined.argmax(1))&(recent!=neighbor.argmax(1))
    result = proposed.copy()
    result[:,:cut] += (strength*protect)[:,None]
    return out,proposed,result


@dataclass
class Continuity:
    previous: Steering
    original: Metric
    restored: Metric

    @classmethod
    def fit(cls,previous,*,donors=None):
        _,a,b = previous.parent.enrolled
        y = previous.parent.base.raw.methods[-1].y
        take = np.ones(len(y),bool) if donors is None else donors
        return cls(previous, Metric.fit(similarity(a,a),y,take), Metric.fit(similarity(b,b),y,take))

    def append(self,names,a,b,y,ids,version):
        return self.fit(self.previous.append(names,a,b,y,ids,version))

    def evaluate(self,x,r,p,incoming):
        tr = self.previous.parent
        hist = tr.base.raw.methods
        cut = len(hist[-2].names) if len(hist)>1 else 0
        z,a,b = tr.enrolled
        if len(hist[-1].names)!=incoming['s_steer'].shape[1]:
            raise ValueError('Class order differs')
        raw,rec = similarity(r,a),similarity(p,b)
        local = gram(x,z)[0]
        from .scalr_wave import kernels
        physical = kernels(x,z).sum(0)+local
        _,combined,direct = tr.spaces['joint'].evidence(x,physical,raw,(raw+rec)*.5)
        def closest(k):
            return k.reshape(len(k),-1,5).max(2)
        raw_cos,rec_cos = self.original.evidence(raw),self.restored.evidence(rec)
        args = incoming['s_steer'], incoming['s_pagr'], closest(local), rec_cos, closest(rec), combined, cut
        primary = contest(*args)
        control = contest(incoming['s_ac_direct'],incoming['s_raw'],closest(local),raw_cos,
                          closest(raw),direct,cut)
        out = dict(recovered_metric=primary[0],reclaim=primary[1],continuity=primary[2],native=control[-1],
                   gentle=contest(*args,strength=.125)[2])
        return out, dict(recovered_cosine=rec_cos,raw_cosine=raw_cos,
                         recovered_nearest=closest(rec),distance=np.sqrt((2-2*combined).clip(min=0.)))

    def predict_one(self,a,b):
        tr = self.previous.parent
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError("Expected one aligned packet")
        x,r,p = views(a,b)
        scores,_ = tr.predict(a,b)
        phase = self.previous.spaces['joint'].evidence(x)
        obs = dict(s_raw=scores['raw'],s_pagr=scores['pagr'],
                   s_steer=add_evidence(scores['transfer'],phase),
                   s_ac_direct=add_evidence(scores['direct'],phase))
        candidates,details = self.evaluate(x,r,p,obs)
        h = tr.base.raw.methods[-1]
        s = candidates['continuity'][0]
        v = np.sort(s)
        prob = np.exp(s-v[-1])
        prob /= prob.sum()
        return dict(classes=h.names,coordinate_version=h.version+'/continuity101',scores=s.copy(),
                    raw=obs['s_raw'][0],restored=obs['s_pagr'][0],direct=candidates['native'][0],
                    distances=details['distance'][0],phase_log_match=phase[0],
                    recovered_cosine=details['recovered_cosine'][0],margin=float(v[-1]-v[-2]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    entropy=float(-prob@np.log(prob.clip(1.e-30))),
                    agree=bool(obs['s_raw'].argmax()==obs['s_pagr'].argmax()))

    def save(self,path):
        base = self.previous.parent.base
        names,ids,y = labels(base)
        payload = {side+'_'+k:value for side in ('original','restored')
                   for k,value in vars(getattr(self,side)).items()}
        with path.open('xb') as f:
            np.savez_compressed(f,names=names,ids=ids,y=y,**payload,version=base.raw.methods[-1].version)

    @classmethod
    def load(cls,path,previous):
        base = previous.parent.base
        names,ids,y = labels(base)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or str(d['version'])!=base.raw.methods[-1].version):
                raise ValueError('Inconsistent continuity bank')
            def metric(side):
                return Metric(*(d[side+'_'+f.name] for f in fields(Metric)))
            return cls(previous,metric('original'),metric('restored'))

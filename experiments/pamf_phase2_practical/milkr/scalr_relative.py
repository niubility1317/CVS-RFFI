"""R38. Competition between a historical decision and an arrival candidate."""
import numpy as np

from . import scalr_prefix as prefix
from .scalr_prefix import loc, wave, votes

NAMES = ('history_margin','arrival_margin','separate_margin','relative')


def compare(previous,now,name):
    k = previous.shape[1]
    out = prefix.advance(previous,now,1.,1.)
    m = loc._margin(previous)
    n = loc._margin(now[:,k:])
    if name=='history_margin':
        contrast = np.tanh(m)
    elif name=='arrival_margin':
        contrast = -np.tanh(n)
    elif name=='separate_margin':
        contrast = np.tanh(m)-np.tanh(n)
    elif name=='relative':
        contrast = np.tanh(m-n)
    else:
        raise ValueError('Unknown margin estimator')
    out[:,:k] += .5*contrast[:,None]
    return out


def infer(chain,states,f,names=NAMES,update=compare):
    if len(states)!=len(chain) or not all(h.path=='S0Q0' for h in chain):
        raise ValueError('A matched raw trajectory is required')
    values = {}
    for j,(h,state) in enumerate(zip(chain,states,strict=True)):
        out,distance,local,z = wave.infer(chain[:j+1],states[:j+1],f)
        signal = state[0].evaluate(f['observed_iq'])[2]
        fused = signal+.5*local
        if not j:
            values = {name:2.5*out['wave']+fused for name in names}
            continue
        now = .25*out['wave']+.75*fused
        values = {name:update(values[name],now,name) for name in names}
    return values,distance,fused,z


def predict_one(chain,states,mapped,names=NAMES,update=compare):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('A single received record is required')
    values,distance,fused,z = infer(chain,states,mapped,names,update)
    h = chain[-1]
    score = values[names[-1]]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=fused[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

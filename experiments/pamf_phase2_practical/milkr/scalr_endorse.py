"""R57. Require a matching source-head vote and pairwise local evidence."""
import numpy as np

from . import scalr_coherent as parent

loc = parent.loc
NAMES = ('dual_head','dual_local','dual_first','endorse')


def advance(previous,updated,local,phase,joint,teacher,name):
    if name not in NAMES:
        raise ValueError('Unknown retention rule')
    out = parent.advance(previous,updated,local,phase,joint,teacher,'coherent')
    k = previous.shape[1]
    if name=='dual_first' and k!=6:
        return out
    i = np.arange(len(previous))
    p = previous.argmax(1)
    q = k+out[:,k:].argmax(1)
    # Only the original six have a corresponding frozen PAMF logit. Never access it by a new ID.
    head = teacher.argmax(1)==p
    pair = local[i,p]>local[i,q]
    agree = head if name=='dual_head' else pair if name=='dual_local' else head&pair
    bonus = 2.*np.tanh(loc._margin(previous))*((p<6)&agree)
    out[:,:k] += bonus[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    if controls:
        raise ValueError('Use the frozen matched reference rows')
    for j,(updated,_,raw,distance,z,_,cross) in enumerate(parent.band.stages(chain,states,f)):
        if not j:
            current = updated
            result = {name:updated for name in NAMES}
            continue
        evidence,_ = states[j][1].estimate(cross)
        phase,joint = evidence[2:4],evidence[4]
        current = updated+phase.mean(0)+joint
        result = {name:advance(prev,updated,raw,phase,joint,f['teacher_probs'],name)
                  for name,prev in result.items()}
    return result,distance,current,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['endorse']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

"""R64. Protect changes attributable to the support-derived profile, independent of TX names."""
import numpy as np

from . import scalr_periodic as parent

loc = parent.loc
NAMES = ('revision_all','revision_conflict','revision_first','revision')


def advance(previous,updated,local,phase,joint,teacher,prior,name):
    if name not in NAMES:
        raise ValueError('Unknown revision policy')
    out = parent.advance(previous,updated,local,phase,joint,teacher,'periodic')
    k = previous.shape[1]
    if name=='revision_first' and k!=teacher.shape[1]:
        return out
    p = previous.argmax(1)
    q = k+out[:,k:].argmax(1)
    # Two counterfactual B decisions on this observation, holding the support fixed.
    eligible = (p<teacher.shape[1])&(p!=prior)
    if name=='revision_conflict':
        eligible &= p!=(updated+joint+phase.mean(0))[:,:k].argmax(1)
    elif name!='revision_all':
        eligible &= ~((local.argmax(1)==q)&(joint.argmax(1)==q))
    out[:,:k] += (2.*np.tanh(loc._margin(previous))*eligible)[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    if controls:
        raise ValueError('Use matched R60 outputs only in scoring')
    signal = parent.wave.project(f['observed_iq'])
    for j,(updated,_,raw,distance,z,_,cross) in enumerate(parent.band.stages(chain,states,f)):
        phase,joint = states[j][1].mappings[0].scores(signal,cross[0])
        current = updated+phase.mean(0)+joint
        if not j:
            prior = updated.argmax(1)
            result = {key:current for key in NAMES}
        else:
            result = {key:advance(prev,updated,raw,phase,joint,f['teacher_probs'],prior,key)
                      for key,prev in result.items()}
    return result,distance,current,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['revision']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

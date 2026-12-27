"""R68. Rerank the arrivals, then corroborate a challenge to a stable incumbent."""
import numpy as np

from . import scalr_revision as revision

parent = revision.parent
loc = parent.loc
NAMES = ('nearest_rank','quorum_hold','quorum')


def nearest(basis, labels, query, gram):
    """One shared bandwidth from distinct within-class support pairs. No query pooling."""
    a,b = np.triu_indices(len(labels),1)
    same = labels[a]==labels[b]
    if not same.any():
        raise ValueError('Repeated supports required')
    scale = max(float(np.median(abs(basis[a[same]]-basis[b[same]]))),1e-6)
    distance = abs(query[:,None]-basis[None])/scale
    similarity = gram/np.sqrt(1.+distance**2)
    peaks = np.stack([similarity[:,labels==j].max(1) for j in range(int(labels.max())+1)],axis=1)
    return parent.band.normalize(peaks)


def advance(previous, updated, local, phase, joint, teacher, prior, peak, name):
    if name not in NAMES:
        raise ValueError('Unknown corroboration rule')
    out = revision.advance(previous,updated,local,phase,joint,teacher,prior,'revision')
    k = previous.shape[1]
    new = out[:,k:]
    if name!='quorum_hold':
        # A change within the arriving cohort preserves its best score exactly.
        new[:] = loc.center(new+peak[:,k:]) + new.max(1,keepdims=True)
    if name!='nearest_rank':
        q = k+new.argmax(1)
        votes = sum((e.argmax(1)==q).astype(int) for e in (local,joint,peak))
        stable = previous.argmax(1)==prior  # prior is always an initial-cohort winner
        cost = .5*np.tanh(loc._margin(previous))*stable*(votes<2)
        new -= cost[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    if controls:
        raise ValueError('Use frozen controls in scoring')
    signal = parent.wave.project(f['observed_iq'])
    for j,(updated,_,raw,distance,z,_,cross) in enumerate(parent.band.stages(chain,states,f)):
        mapping = states[j][1].mappings[0]
        phase,joint = mapping.scores(signal,cross[0])
        current = updated+phase.mean(0)+joint
        if not j:
            prior = updated.argmax(1)
            result = {key:current for key in NAMES}
        else:
            peak = nearest(mapping.basis,chain[j].y,mapping.profile.transform(signal),cross[0])
            result = {key:advance(prev,updated,raw,phase,joint,f['teacher_probs'],prior,peak,key)
                      for key,prev in result.items()}
    return result,distance,current,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['quorum']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

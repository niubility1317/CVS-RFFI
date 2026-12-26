"""R31: classify arrivals against the prefix without reordering accepted identities."""
import numpy as np

from . import scalr_wave as wave

loc = wave.loc
votes = wave.pressure.votes
NAMES = ('prefix_free','prefix_order','prefix_soft','prefix')


def advance(previous,now,inheritance,bonus):
    k = previous.shape[1]
    old,new = now[:,:k],now[:,k:]
    z = inheritance*loc.center(previous)+(1-inheritance)*loc.center(old)
    same = previous.argmax(1)==old.argmax(1)
    confidence = np.tanh(loc._margin(previous))*(.5+.5*same)
    difference = old.max(1)-new.max(1)+bonus*confidence
    return np.column_stack((loc.center(z)+difference[:,None],loc.center(new)))


def infer(chain,states,f):
    if len(states)!=len(chain) or not all(h.path=='S0Q0' for h in chain):
        raise ValueError('A matched raw trajectory is required')
    values = {}
    for j,(h,state) in enumerate(zip(chain,states,strict=True)):
        out,distance,local,stability = wave.infer(chain[:j+1],states[:j+1],f)
        signal = state[0].evaluate(f['observed_iq'])[2]
        fused = signal+.5*local
        if j==0:
            initial = 2.5*out['wave']+fused
            values = {name:initial for name in NAMES}
            continue
        now = .25*out['wave']+.75*fused
        values = dict(prefix_free=now,
                      prefix_order=advance(values['prefix_order'],now,1.,0.),
                      prefix_soft=advance(values['prefix_soft'],now,.5,1.),
                      prefix=advance(values['prefix'],now,1.,1.))
    return values,distance,fused,stability


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('A single received record is required')
    values,distance,fused,z = infer(chain,states,mapped)
    h = chain[-1]
    score = values['prefix']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=fused[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

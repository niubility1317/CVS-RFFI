"""Old candidate credibility from agreement, with an exemption for unanimous arrivals."""
import numpy as np

from . import scalr_spectral as prior
from .scalr_spectral import wave, votes, loc, Spectral

NAMES = ('guard_margin','guard_vote','guard_any','guard')


def update(previous,now,extra,name):
    k = previous.shape[1]
    winner = previous.argmax(1)
    candidate = (now+.5*extra.mean(0))[:,k:].argmax(1)+k
    views = (now,extra[0],extra[1])
    agree = np.mean([s[:,:k].argmax(1)==winner for s in views],axis=0)
    unanimous = np.logical_and.reduce([s.argmax(1)==candidate for s in views])
    gain = np.tanh(loc._margin(previous))
    if name not in NAMES:
        raise ValueError('Unknown protection mode')
    if name!='guard_any':
        gain *= winner<6
    if name!='guard_margin':
        gain *= agree
    if name in ('guard','guard_any'):
        gain *= ~unanimous
    score = prior.update(previous,now,extra,'spectral')
    score[:,:k] += gain[:,None]
    return score


def infer(chain,states,f,*,controls=False):
    if len(states)!=len(chain) or not all(h.path=='S0Q0' for h in chain):
        raise ValueError('A matching raw state is required')
    banks,models = zip(*states,strict=True)
    for j,(h,bank,model) in enumerate(zip(chain,banks,models,strict=True)):
        outputs,distance,local,z = wave.infer(chain[:j+1],banks[:j+1],f)
        fused = bank[0].evaluate(f['observed_iq'])[2]+.5*local
        if not j:
            base = fixed = 2.5*outputs['wave']+fused
            result = {name:base for name in NAMES}
            held = {name:base for name in prior.HELD}
            continue
        if model.stage!=h.version:
            raise ValueError('Different spectral state')
        extra,held = model.evaluate(f['observed_iq'])
        now = .25*outputs['wave']+.75*fused
        result = {name:update(value,now,extra,name) for name,value in result.items()}
        if controls:
            base = prior.update(base,now,extra,'spectral')
            fixed = prior.advance(fixed,now,1.,1.)
    if controls:
        inputs = {a:b for a,b in f.items() if a!='observed_iq'}
        anchors = h.anchor.evaluate(inputs,f['z_id'],f['teacher_probs'])
        result.update(spectral=base,prefix=fixed,parallel=anchors['parallel' if j else 'B_R'],**held)
    return result,distance,fused,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Expected one received record')
    result,distance,raw,z = infer(chain,states,mapped)
    h = chain[-1]
    scores = result['guard']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

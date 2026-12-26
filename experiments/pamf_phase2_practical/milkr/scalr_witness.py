"""R50. Sharper subband evidence with reciprocal, per-observation corroboration."""
import numpy as np

from . import scalr_subband as band

loc = band.loc
NAMES = ('w_power','w_vote','w_keep','witness')
HELD = ('w_old0','w_joint0','w_old1','w_joint1')


class Bank(band.Bank):
    @staticmethod
    def kernel(x,y):
        return band.gram(x,y,sharp=True)

    def sharpen(self,cross):
        if len(self.weights)!=3:
            raise ValueError('Missing high-order kernel')
        v = band.wave.evidence(cross[2:],self.weights[2:],self.bias[2:])[0]
        held = {name:.75*v[0]+.25*v[j+2] for j,name in enumerate(HELD)}
        return .75*band.normalize(v[0])+.25*band.normalize(v[1]),held


def advance(previous,updated,local,name):
    if name not in NAMES:
        raise ValueError('Unknown corroboration rule')
    # The free policy already includes the R40 first-step and R31 later-step bonuses.
    out = band.free_scores(previous,updated)
    if name=='w_power':
        return out
    k = previous.shape[1]
    before = previous.argmax(1)
    after = updated[:,k:].argmax(1)+k
    vote = local.argmax(1)
    confidence = np.tanh(loc._margin(previous))
    bonus = confidence*((before<6)&(before==vote))
    if name!='w_keep':
        challenge = np.tanh(loc._margin(updated[:,k:]))
        bonus -= (1-confidence)*challenge*(after==vote)
    out[:,:k] += bonus[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    for j,(updated,reference,raw,distance,z,held,cross) in enumerate(band.stages(chain,states,f)):
        model = states[j][1]
        sharp,excluded = model.sharpen(cross)
        if not j:
            current = updated
            result = {key:updated for key in NAMES}
            free = protected = updated
        else:
            current = updated+.5*sharp
            result = {key:advance(prev,updated if key=='w_vote' else current,raw,key)
                      for key,prev in result.items()}
            if controls:
                free = band.advance(free,reference,updated,'band_free')
                protected = band.advance(protected,reference,updated,'subband')
    # Same KRR for all labels, leave identities out of the metric estimate only.
    for key,old in zip(HELD,band.HELD,strict=True):
        result[key] = .75*held[old]+.25*excluded[key]
    if controls:
        inputs = {key:v for key,v in f.items() if key!='observed_iq'}
        anchor = chain[-1].anchor.evaluate(inputs,f['z_id'],f['teacher_probs'])
        result.update(spectral=reference,parallel=anchor['parallel' if j else 'B_R'],
                      band_free=free,subband=protected)
    return result,distance,current,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['witness']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

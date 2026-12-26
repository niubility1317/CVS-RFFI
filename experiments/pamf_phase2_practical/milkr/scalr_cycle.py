"""R52. Dual-scale phase of lag-80 autocorrelation, one raw observation at a time."""
import numpy as np

from . import scalr_subband as band

loc = band.loc
NAMES = ('lag_fine','lag_wide','lag_free','cycle')
HELD = ('lag_old0','lag_joint0','lag_old1','lag_joint1')


def phase(x):
    r = (x[:,80:]*x[:,:-80].conj()).sum(1)
    return r/np.maximum(abs(r),1e-8)


def phase_gram(x,y):
    distance = abs(phase(x)[:,None]-phase(y)[None,:])**2
    return np.stack([np.exp(-distance/(2*t*t)) for t in (.08,.24)])


class Bank(band.Bank):
    @staticmethod
    def kernel(x,y):
        return np.concatenate((band.gram(x,y),phase_gram(x,y)))

    def delayed(self,cross):
        if len(self.weights)!=4:
            raise ValueError('Missing delay kernels')
        v = band.wave.evidence(cross[2:],self.weights[2:],self.bias[2:])
        held = {name:(.75*v[:,0]+.25*v[:,j+2]).mean(0) for j,name in enumerate(HELD)}
        return .75*band.normalize(v[:,0])+.25*band.normalize(v[:,1]),held


def advance(previous,updated,local,delay,name):
    if name not in NAMES:
        raise ValueError('Unknown delay policy')
    extra = delay[0] if name=='lag_fine' else delay[1] if name=='lag_wide' else delay.mean(0)
    scores = updated+extra
    out = band.free_scores(previous,scores)
    if name=='cycle':
        k = previous.shape[1]
        i = np.arange(len(previous))
        p = previous.argmax(1)
        q = k+scores[:,k:].argmax(1)
        agrees = (p<6)&(local.argmax(1)==p)&(extra[i,p]>=extra[i,q])
        bonus = np.tanh(loc._margin(previous))*agrees
        out[:,:k] += bonus[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    for j,(updated,reference,raw,distance,z,held,cross) in enumerate(band.stages(chain,states,f)):
        delay,excluded = states[j][1].delayed(cross)
        if not j:
            current = updated
            result = {name:updated for name in NAMES}
            free = protected = updated
        else:
            current = updated+delay.mean(0)
            result = {name:advance(prev,updated,raw,delay,name) for name,prev in result.items()}
            if controls:
                free = band.advance(free,reference,updated,'band_free')
                protected = band.advance(protected,reference,updated,'subband')
    for key,old in zip(HELD,band.HELD,strict=True):
        result[key] = .6*held[old]+.4*excluded[key]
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
    scores = result['cycle']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

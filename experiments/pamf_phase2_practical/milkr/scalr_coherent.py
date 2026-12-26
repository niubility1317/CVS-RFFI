"""R54. Resolve phase winding across repeated segments, then match phase and subband jointly."""
import numpy as np

from . import scalr_cycle as cycle

band,loc = cycle.band,cycle.loc
NAMES = ('co_slope','co_product','co_memory','coherent')
HELD = ('co_old0','co_joint0','co_old1','co_joint1')


def slope(x):
    delays=np.arange(80,141,20)
    values=[]
    for lag in delays:
        t=np.arange(30,220-lag)
        t=t[(t<90)|(t>=110)]
        r=(x[:,t+lag]*x[:,t].conj()).sum(1)
        values.append(r/np.maximum(abs(r),1e-8))
    v=np.stack(values,axis=1)
    base=np.angle((v[:,1:]*v[:,:-1].conj()).sum(1))
    residual=np.angle(v*np.exp(-1j*base[:,None]*(delays/20)))
    estimate=4*base+np.mean(residual*(80/delays),axis=1)
    return np.exp(1j*estimate)


def phase_gram(x,y):
    dist = abs(slope(x)[:,None]-slope(y)[None,:])**2
    return np.stack([np.exp(-dist/(2*t*t)) for t in (.08,.24)])


class Bank(band.Bank):
    @staticmethod
    def kernel(x,y):
        # First four rows reproduce R52. The Schur product is positive semidefinite.
        base = cycle.Bank.kernel(x,y)
        drift = phase_gram(x,y)
        joint = base[:1]*drift.mean(0,keepdims=True)
        return np.concatenate((base,drift,joint))

    def estimate(self,cross):
        if len(self.weights)!=7:
            raise ValueError('Expected matched slope and interaction kernels')
        v = band.wave.evidence(cross[2:],self.weights[2:],self.bias[2:])
        def mix(value):
            return .5*(value[2:4].mean(0)+value[4])
        held = {name:mix(.75*v[:,0]+.25*v[:,j+2]) for j,name in enumerate(HELD)}
        return .75*band.normalize(v[:,0])+.25*band.normalize(v[:,1]),held


def advance(previous,updated,local,phase,joint,teacher,name):
    if name not in NAMES:
        raise ValueError('Unknown multi-delay rule')
    evidence = updated+(joint if name in ('co_product','coherent') else 0.)
    out = cycle.advance(previous,evidence,local,phase,'cycle')
    if name in ('co_memory','coherent'):
        k = previous.shape[1]
        i = np.arange(len(previous))
        p = previous.argmax(1)
        drift = phase.mean(0)
        q = k+(evidence+drift)[:,k:].argmax(1)
        # The frozen head only has the initial six columns. Historical entrants have no head.
        keep = np.where(p<6,teacher.argmax(1)==p,drift[i,p]>drift[i,q])
        bonus = 1.5*np.tanh(loc._margin(previous))*keep
        out[:,:k] += bonus[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    for j,(updated,reference,raw,distance,z,held,cross) in enumerate(band.stages(chain,states,f)):
        evidence,excluded = states[j][1].estimate(cross)
        if not j:
            current = updated
            result = {name:updated for name in NAMES}
            free = protected = original = updated
        else:
            phase,joint = evidence[2:4],evidence[4]
            current = updated+phase.mean(0)+joint
            result = {name:advance(prev,updated,raw,phase,joint,f['teacher_probs'],name)
                      for name,prev in result.items()}
            if controls:
                free = band.advance(free,reference,updated,'band_free')
                protected = band.advance(protected,reference,updated,'subband')
                original = cycle.advance(original,updated,raw,evidence[:2],'cycle')
    for key,old in zip(HELD,band.HELD,strict=True):
        result[key] = (1.5*held[old]+2*excluded[key])/3.5
    if controls:
        inputs = {key:v for key,v in f.items() if key!='observed_iq'}
        anchor = chain[-1].anchor.evaluate(inputs,f['z_id'],f['teacher_probs'])
        result.update(spectral=reference,parallel=anchor['parallel' if j else 'B_R'],
                      band_free=free,subband=protected,cycle=original)
    return result,distance,current,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['coherent']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

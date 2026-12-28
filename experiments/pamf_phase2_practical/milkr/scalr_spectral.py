"""R43. Local spectral contrast and adjacent-bin phase under raw registration."""
from dataclasses import dataclass

import numpy as np

from .scalr_prefix import loc, wave, votes, advance
from . import scalr_modulate as modulate

HELD = ('spec_old0','spec_joint0','spec_old1','spec_joint1')


def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=1,keepdims=True),1e-12)


def views(x):
    f = np.fft.fft(x,axis=1,norm='ortho')
    amplitude = np.abs(f)
    background = sum(np.roll(amplitude,i,axis=1) for i in range(-6,7))/13
    phase = f[:,1:]*f[:,:-1].conj()
    return unit(phase/np.sqrt(np.abs(phase)+1e-7)),unit(amplitude/(background+1e-5))


def gram(a,b):
    return np.stack([np.abs(u@v.conj().T)**2 for u,v in zip(a,b,strict=True)])


@dataclass
class Spectral:
    stage: str
    basis: tuple
    weights: np.ndarray
    bias: np.ndarray
    scale: np.ndarray

    @classmethod
    def fit(cls,h,bank):
        if h.path not in loc.NEIGHBOR_PATHS or h.version!=bank.stage or len(h.y)!=len(bank.support):
            raise ValueError('A matching raw support bank is required')
        basis = views(bank.support)
        g = gram(basis,basis)
        val = np.empty((2,2,len(h.y),len(h.names)))
        for tr,te in wave.physical_folds(h.y,h.ids):
            coef = wave.fit_operators(g[:,tr][:,:,tr],h.y[tr],('joint',))
            val[:,:,te] = wave.evidence(g[:,te][:,:,tr],*coef)
        scale = np.sqrt((val**2).mean((2,3))).clip(min=1e-8)
        return cls(h.version,basis,*wave.fit_operators(g,h.y,('joint',*wave.HELD)),scale)

    def evaluate(self,iq):
        g = gram(views(wave.project(iq)),self.basis)
        scores = wave.evidence(g,self.weights,self.bias)
        adjusted = (scores[:,:2]/self.scale[:,:,None,None]).mean(1)
        # Raw, uncalibrated scores for the disjoint domain-estimation comparison.
        held = {name:.5*(scores[:,0]+scores[:,2+j]).mean(0) for j,name in enumerate(HELD)}
        return adjusted,held

    def save(self,path):
        with path.open('xb') as stream:
            np.savez_compressed(stream,stage=self.stage,phase=self.basis[0],amplitude=self.basis[1],
                                weights=self.weights,bias=self.bias,scale=self.scale)

    @classmethod
    def load(cls,path,h):
        with np.load(path,allow_pickle=False) as data:
            if h.path not in loc.NEIGHBOR_PATHS or data['stage'].item()!=h.version or len(data['phase'])!=len(h.y):
                raise ValueError('Mismatched spectral state')
            return cls(h.version,(data['phase'],data['amplitude']),data['weights'],data['bias'],data['scale'])


CANDIDATES = ('spec_phase','spec_amp','spec_always','spec_fixed','spectral')
NAMES = (*CANDIDATES,*HELD)


def update(previous,now,extra,name):
    if name=='spec_phase':
        increment = extra[0]
    elif name=='spec_amp':
        increment = extra[1]
    elif name in ('spec_always','spec_fixed','spectral'):
        increment = extra.mean(0)
    else:
        raise ValueError('Unknown spectral rule')
    adjusted = now+.5*increment
    if name=='spec_always' or (name!='spec_fixed' and previous.shape[1]==6):
        return modulate.compare(previous,adjusted,'modulate')
    return advance(previous,adjusted,1.,1.)


def infer(chain,states,f,*,controls=False):
    if len(states)!=len(chain) or not all(h.path=='S0Q0' for h in chain):
        raise ValueError('A matched raw trajectory is required')
    base,models = zip(*states,strict=True)
    for j,(h,bank,model) in enumerate(zip(chain,base,models,strict=True)):
        out,distance,local,z = wave.infer(chain[:j+1],base[:j+1],f)
        signal = bank[0].evaluate(f['observed_iq'])[2]
        fused = signal+.5*local
        if not j:
            initial = 2.5*out['wave']+fused
            values = {a:initial for a in CANDIDATES}
            held = {a:initial for a in HELD}
            fixed = prior = initial
            continue
        if model.stage!=h.version:
            raise ValueError('Different spectral stage')
        extra,held = model.evaluate(f['observed_iq'])
        now = .25*out['wave']+.75*fused
        values = {a:update(values[a],now,extra,a) for a in CANDIDATES}
        if controls:
            fixed = advance(fixed,now,1.,1.)
            prior = modulate.compare(prior,now,'modulate')
    values.update(held)
    if controls:
        mapped = {k:v for k,v in f.items() if k!='observed_iq'}
        scores = h.anchor.evaluate(mapped,f['z_id'],f['teacher_probs'])
        values.update(prefix=fixed,modulate=prior,parallel=scores['parallel' if j else 'B_R'],
                      wave=out['wave'])
    return values,distance,fused,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only one raw received record may be predicted')
    values,distance,fused,z = infer(chain,states,mapped)
    h = chain[-1]
    score = values['spectral']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=fused[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

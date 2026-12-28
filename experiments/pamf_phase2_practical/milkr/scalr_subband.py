"""R48. Per-record, locally phase-invariant frequency projectors over matched R43 states."""
from dataclasses import dataclass

import numpy as np

from . import scalr_spectral as parent

wave,loc = parent.wave,parent.loc
HELD = ('band_old0','band_joint0','band_old1','band_joint1')
NAMES = ('band_free','band_rank','band_mix','band_margin','subband')


def windows(x):
    f = np.fft.fftshift(np.fft.fft(x,axis=1,norm='ortho'),axes=1)
    for width,cut in ((8,48),(16,32)):
        view = np.lib.stride_tricks.sliding_window_view(f[:,cut:256-cut],width,axis=1)[:,::width//2]
        norm = np.linalg.norm(view,axis=-1,keepdims=True)
        yield (view/np.maximum(norm,1e-10)).transpose(1,0,2).copy()


def gram(x,y,*,sharp=False):
    out = []
    for a,b in zip(windows(x),windows(y),strict=True):
        # Sum squared rank-one projector kernels. No cross-query products.
        response = abs(a@b.conj().transpose(0,2,1))**4
        out.append(response.mean(0))
        if sharp and len(out)==1:
            eighth = (response**2).mean(0)
    if sharp:
        out.append(eighth)
    return np.stack(out)


def normalize(z):
    v = z-z.mean(-1,keepdims=True)
    return v/np.sqrt(np.mean(v*v,axis=-1,keepdims=True)).clip(min=1e-8)


@dataclass
class Bank:
    stage: str
    weights: np.ndarray
    bias: np.ndarray
    spectral: object
    kernel = staticmethod(gram)

    @classmethod
    def fit(cls,h,bank):
        if h.path!='S0Q0' or h.version!=bank.stage or len(h.y)!=len(bank.support):
            raise ValueError('Raw registration mismatch')
        g = cls.kernel(bank.support,bank.support)
        coef = wave.fit_operators(g,h.y,('joint',*wave.HELD))
        source = parent.Spectral.fit(h,bank) if len(h.names)>6 else None
        return cls(h.version,*coef,source)

    def evidence(self,cross):
        v = wave.evidence(cross[:2],self.weights[:2],self.bias[:2])
        # Holdout pairs share the classifier and use no scale fitted on excluded identities.
        held = {name:(.75*v[:,0]+.25*v[:,j+2]).mean(0) for j,name in enumerate(HELD)}
        return (.75*normalize(v[:,0])+.25*normalize(v[:,1])).mean(0),held

    def save(self,file):
        extra = {}
        if self.spectral is not None:
            s = self.spectral
            extra = dict(phase=s.basis[0],amplitude=s.basis[1],sw=s.weights,sb=s.bias,scale=s.scale)
        with file.open('xb') as stream:
            np.savez_compressed(stream,stage=self.stage,weights=self.weights,bias=self.bias,**extra)

    @classmethod
    def load(cls,file,h):
        with np.load(file,allow_pickle=False) as d:
            if h.path not in loc.NEIGHBOR_PATHS or d['stage'].item()!=h.version or d['weights'].shape[-2:]!=(len(h.y),len(h.names)):
                raise ValueError('Wrong local kernel stage')
            s = (parent.Spectral(h.version,(d['phase'],d['amplitude']),d['sw'],d['sb'],d['scale'])
                 if len(h.names)>6 else None)
            return cls(h.version,d['weights'],d['bias'],s)


def free_scores(previous,updated):
    k = previous.shape[1]
    return (parent.modulate.compare(previous,updated,'modulate') if k==6
            else parent.advance(previous,updated,1.,1.))


def advance(previous,reference,updated,name):
    k = previous.shape[1]
    proposed = free_scores(previous,updated)
    original_gap = reference[:,:k].max(1)-reference[:,k:].max(1)
    new_gap = proposed[:,:k].max(1)-proposed[:,k:].max(1)
    gap = .5*(original_gap+new_gap)
    original_winner = previous.argmax(1)<6
    if name=='band_free':
        gap = new_gap
    elif name=='band_rank':
        gap = original_gap
    elif name=='band_margin':
        gap += original_winner*np.tanh(loc._margin(previous))
    elif name=='subband':
        gap = np.where(original_winner & (original_gap>=0),original_gap,gap)
    elif name!='band_mix':
        raise ValueError('Unknown local kernel policy')
    return np.column_stack((loc.center(previous)+gap[:,None],loc.center(updated[:,k:])))


def stages(chain,states,f):
    if not chain or len(states)!=len(chain) or chain[0].path not in loc.NEIGHBOR_PATHS or any(h.path!=chain[0].path for h in chain):
        raise ValueError('Expected one consistent registration path')
    banks,models = zip(*states,strict=True)
    iq = f['observed_iq']
    # Wave.append concatenates immutable samples. Every earlier kernel uses only its own columns.
    cross = models[-1].kernel(wave.project(iq),banks[-1][0].support)
    for j,(h,bank,model) in enumerate(zip(chain,banks,models,strict=True)):
        if model.stage!=h.version or bank[0].stage!=h.version:
            raise ValueError('Inconsistent local band state')
        local,held = model.evidence(cross[:,:,:len(h.y)])
        values,distance,raw,z = wave.infer(chain[:j+1],banks[:j+1],f)
        fused = bank[0].evaluate(iq)[2]+.5*raw
        if not j:
            reference = 2.5*values['wave']+fused
            updated = reference+.5*local
            yield updated,reference,raw,distance,z,held,cross[:,:,:len(h.y)]
            continue
        extra = model.spectral.evaluate(iq)[0]
        now = .25*values['wave']+.75*fused
        reference = parent.update(reference,now,extra,'spectral')
        updated = now+.5*extra.mean(0)+1.5*local
        yield updated,reference,raw,distance,z,held,cross[:,:,:len(h.y)]


def infer(chain,states,f,*,controls=False):
    for j,(updated,reference,_,distance,z,held,_) in enumerate(stages(chain,states,f)):
        if not j:
            result = {name:updated for name in NAMES}
        else:
            result = {key:advance(previous,reference,updated,key) for key,previous in result.items()}
    result.update(held)
    if controls:
        inputs = {key:v for key,v in f.items() if key!='observed_iq'}
        anchor = chain[-1].anchor.evaluate(inputs,f['z_id'],f['teacher_probs'])
        result.update(spectral=reference,parallel=anchor['parallel' if j else 'B_R'])
    return result,distance,updated,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['subband']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

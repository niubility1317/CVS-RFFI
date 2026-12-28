"""R60. Fit the repetition and coherence profile from the current support only."""
from dataclasses import dataclass

import numpy as np

from . import scalr_subband as band

wave,loc = band.wave,band.loc
NAMES = ('period_late','period_fixed','period_early','periodic')
HELD = ('period_old0','period_joint0','period_old1','period_joint1')


def unit(v):
    return v/np.maximum(abs(v),1e-10)


@dataclass
class Profile:
    delays: np.ndarray
    window: np.ndarray

    @classmethod
    def fit(cls,x):
        """Use normalized complex records, no names, class indices or query rows."""
        n = x.shape[1]
        start = max(2,int(np.sqrt(n)))
        if start>n//4 or len(x)==0:
            raise ValueError('Expected nonempty supports spanning several periods')
        ac = np.fft.ifft(abs(np.fft.fft(x,n=2*n,axis=1))**2,axis=1)
        period = start+int(np.argmax(np.median(abs(ac[:,start:n//4+1]),axis=0)))
        first = int(np.ceil(n/(4*period)))
        last = max(first+1,int(np.floor(.6*n/period)))
        delays = period*np.arange(first,last+1)
        power = (abs(x)**2).mean(0)
        span = max(1,int(np.sqrt(n)/4))
        window = np.zeros((len(delays),n))
        for row,d in zip(window,delays,strict=True):
            corr = x[:,d:]*x[:,:-d].conj()
            aligned = corr*unit(corr.sum(1))[:,None].conj()
            strength = aligned.real.mean(0)/np.sqrt(power[d:]*power[:-d]).clip(min=1e-12)
            row[:-d] = np.convolve(strength.clip(0,1),np.ones(span)/span,mode='same')**8
        return cls(delays,window)

    def transform(self,x):
        if x.ndim!=2 or x.shape[1]!=self.window.shape[1]:
            raise ValueError('Different observation lengths')
        values = np.stack([((x[:,d:]*x[:,:-d].conj())*row[:-d]).sum(1)
                           for d,row in zip(self.delays,self.window,strict=True)],axis=1)
        v = unit(values)
        order = self.delays/(self.delays[1]-self.delays[0])
        step = np.angle((v[:,1:]*v[:,:-1].conj()).sum(1))
        residual = np.angle(v*np.exp(-1j*step[:,None]*order))
        return np.exp(1j*order[0]*(step+(residual/order).mean(1)))


def kernels(x,y,spectral):
    dist = abs(x[:,None]-y[None])**2
    ph = np.stack([np.exp(-dist/(2*s*s)) for s in (.08,.24)])
    return np.concatenate((ph,ph*spectral))


@dataclass
class Mapping:
    profile: Profile
    basis: np.ndarray
    coef: np.ndarray
    offset: np.ndarray

    @classmethod
    def fit(cls,x,g,y,mask=None):
        mapper = Profile.fit(x if mask is None else x[mask])
        basis = mapper.transform(x)
        grams = kernels(basis,basis,g)
        # Same classification support in the two held arms. Only profile estimation changes.
        coef,offset = wave.fit_operators(grams,y,('joint',) if mask is None else ())
        return cls(mapper,basis,coef,offset)

    def scores(self,x,g):
        v = wave.evidence(kernels(self.profile.transform(x),self.basis,g),self.coef,self.offset)
        if self.coef.shape[1]==1:
            return v[:,0].mean(0)
        values = .75*band.normalize(v[:,0])+.25*band.normalize(v[:,1])
        return values[:2],values[2:].mean(0)


@dataclass
class Bank(band.Bank):
    mappings: tuple

    @classmethod
    def fit(cls,h,bank):
        if h.path not in loc.NEIGHBOR_PATHS or h.version!=bank.stage or len(h.y)!=len(bank.support):
            raise ValueError('Mismatched observed support')
        x = bank.support
        g = band.gram(x,x)
        coef = wave.fit_operators(g,h.y,('joint',*wave.HELD))
        spec = band.parent.Spectral.fit(h,bank) if len(h.names)>6 else None
        maps = [Mapping.fit(x,g[0],h.y)]
        for fold in (0,1):
            keep = ~((h.y<6)&(h.y%2==fold))
            for select in (keep&(h.y<6),keep):
                maps.append(Mapping.fit(x,g[0],h.y,select))
        return cls(h.version,*coef,spec,tuple(maps))

    def payload(self):
        extra = {}
        for i,op in enumerate(self.mappings):
            for key,v in (('delays',op.profile.delays),('window',op.profile.window),('basis',op.basis),
                          ('coef',op.coef),('offset',op.offset)):
                extra[f'{key}_{i}'] = v
        s = self.spectral
        if s is not None:
            extra.update(phase=s.basis[0],amplitude=s.basis[1],sw=s.weights,sb=s.bias,scale=s.scale)
        return dict(stage=self.stage,weights=self.weights,bias=self.bias,**extra)

    def save(self,file):
        with file.open('xb') as stream:
            np.savez_compressed(stream,**self.payload())

    @classmethod
    def load(cls,file,h):
        b = band.Bank.load(file,h)
        with np.load(file,allow_pickle=False) as d:
            ops = tuple(Mapping(Profile(d[f'delays_{i}'],d[f'window_{i}']),d[f'basis_{i}'],
                                d[f'coef_{i}'],d[f'offset_{i}']) for i in range(5))
        return cls(b.stage,b.weights,b.bias,b.spectral,ops)


def advance(previous,updated,local,phase,joint,teacher,name):
    """Group policy using only score columns. The initial cohort size comes from the head."""
    if name not in NAMES:
        raise ValueError('Unknown periodic decision')
    k,initial = previous.shape[1],teacher.shape[1]
    drift = phase.mean(0)
    now = updated+joint+drift
    out = (band.parent.modulate.compare(previous,now,'modulate') if k==initial
           else band.parent.advance(previous,now,1.,1.))
    i = np.arange(len(previous))
    p = previous.argmax(1)
    q = k+now[:,k:].argmax(1)
    confidence = np.tanh(loc._margin(previous))
    original = p<initial
    source = teacher.argmax(1)==p
    local_winner = local.argmax(1)
    agrees = original&(local_winner==p)&(drift[i,p]>=drift[i,q])
    keep = np.where(original,source,drift[i,p]>drift[i,q])
    pair = original&source&(local[i,p]>local[i,q])
    bonus = confidence*(agrees+1.5*keep+2.*pair)
    if name in ('periodic','period_late'):
        corroborated = (local_winner==q)|(joint.argmax(1)==q)
        bonus -= np.tanh(loc._margin(now[:,k:]))*corroborated
    out[:,:k] += bonus[:,None]
    return out


def infer(chain,states,f,*,controls=False):
    if controls:
        raise ValueError('Reference prediction is handled separately')
    signal = wave.project(f['observed_iq'])
    for j,(updated,_,raw,distance,z,_,cross) in enumerate(band.stages(chain,states,f)):
        maps = states[j][1].mappings
        phase,joint = maps[0].scores(signal,cross[0])
        current = updated+phase.mean(0)+joint
        if not j:
            result = {key:(current if key in ('periodic','period_early') else updated) for key in NAMES}
        else:
            result = {key:advance(prev,updated,raw,phase,joint,f['teacher_probs'],key)
                      for key,prev in result.items()}
    for key,op in zip(HELD,maps[1:],strict=True):
        result[key] = op.scores(signal,cross[0])
    return result,distance,current,z


def predict_one(chain,states,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    result,distance,raw,z = infer(chain,states,mapped)
    scores = result['periodic']
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]))

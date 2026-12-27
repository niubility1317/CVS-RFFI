"""R70. Use shared periodic correlations of registered supports to revise errors."""
from dataclasses import dataclass, fields

import numpy as np

from . import scalr_periodic as parent, scalr_revision as revision

band, wave, loc = parent.band, parent.wave, parent.loc
NAMES = ('phase_off','phase_old','phase_start','rephase')
HELD = ('adapt_old0','adapt_joint0','adapt_old1','adapt_joint1')


def derotate(x,omega):
    return x*np.exp(-1j*omega[:,None]*np.arange(x.shape[1]))


def initial(x,profile):
    """Unwrap the principal phase using adjacent integer multiples of the fitted period."""
    d = profile.delays
    terms = np.stack([((x[:,lag:]*x[:,:-lag].conj())*w[:-lag]).sum(1)
                      for lag,w in zip(d,profile.window,strict=True)],axis=1)
    v = parent.unit(terms)
    omega = np.angle((v[:,1:]*v[:,:-1].conj()).sum(1))/(d[1]-d[0])
    residual = np.angle(v*np.exp(-1j*omega[:,None]*d))
    return omega+(residual/d).mean(1)


def correlations(x,profile):
    """Each template is fitted to the permitted support subset, never to a query batch."""
    z = derotate(x,initial(x,profile))
    n = x.shape[1]
    lags = np.arange(profile.delays[1]-profile.delays[0],int(.75*n),profile.delays[1]-profile.delays[0])
    power = (abs(z)**2).mean(0)
    template = np.zeros((len(lags),n),complex)
    for row,d in zip(template,lags,strict=True):
        corr = (z[:,d:]*z[:,:-d].conj()).mean(0)
        h = corr/np.sqrt(power[d:]*power[:-d]).clip(min=1e-12)
        row[:-d] = h.conj()*abs(h)**3
    return lags,template


def transform(x,profile,lags,template):
    """One curvature-scaled update to align the per-record phase increments."""
    omega = initial(x,profile)
    z = derotate(x,omega)
    v = np.stack([(z[:,d:]*z[:,:-d].conj())@h[:-d]
                  for d,h in zip(lags,template,strict=True)],axis=1)
    curvature = v.real.clip(min=0)@(lags**2)
    # A flat template supplies no phase update. Keep the input estimate in that case.
    step = np.divide(v.imag@lags,curvature,out=np.zeros_like(omega),where=curvature>1e-10)
    omega += step
    return np.exp(1j*profile.delays[0]*omega),derotate(x,omega)


def kernels(left,right,raw,aligned,width):
    dist = abs(left[:,None]-right[None])
    narrow = np.stack([np.exp(-.5*(dist/t)**2) for t in (width,2*width)])
    broad = np.stack([np.exp(-.5*(dist/t)**2) for t in (.08,.24)])
    return np.concatenate([narrow*raw,narrow*aligned,broad,broad*aligned])


@dataclass
class Adaptation:
    delays: np.ndarray
    window: np.ndarray
    lags: np.ndarray
    template: np.ndarray
    phase: np.ndarray
    aligned: np.ndarray
    width: float
    coef: np.ndarray
    bias: np.ndarray

    @classmethod
    def fit(cls,x,y,raw,select,mode):
        profile = parent.Profile.fit(x[select])
        lags,template = correlations(x[select],profile)
        phase,aligned = transform(x,profile,lags,template)
        i,j = np.triu_indices(len(y),1)
        pairs = select[i]&select[j]&(y[i]==y[j])
        if not pairs.any():
            raise ValueError('Need distinct within-class support pairs')
        width = max(float(np.median(abs(phase[i[pairs]]-phase[j[pairs]]))),1e-5)
        g = kernels(phase,phase,raw,band.gram(aligned,aligned)[0],width)
        # Both identity-exclusion arms use only ordinary KRR on all classifier labels.
        coef,bias = wave.fit_operators(g,y,() if mode is None else (mode,))
        return cls(profile.delays,profile.window,lags,template,phase,aligned,width,coef,bias)

    def scores(self,x,raw):
        phase,aligned = transform(x,parent.Profile(self.delays,self.window),self.lags,self.template)
        g = kernels(phase,self.phase,raw,band.gram(aligned,self.aligned)[0],self.width)
        ev = band.normalize(wave.evidence(g,self.coef,self.bias))
        score = ev[:,0] if ev.shape[1]==1 else .75*ev[:,0]+.25*ev[:,1]
        return 2*score.mean(0)


@dataclass
class Bank(parent.Bank):
    changes: tuple

    @classmethod
    def fit(cls,h,bank):
        base = parent.Bank.fit(h,bank)
        x,y = bank.support,h.y
        raw = band.gram(x,x)[0]
        old = y<h.features['teacher_probs'].shape[1]
        sets = [(np.ones(len(y),bool),'joint'),(old,'old')]
        for fold in (0,1):
            keep = ~(old&(y%2==fold))
            sets.extend([(keep&old,None),(keep,None)])
        changes = tuple(Adaptation.fit(x,y,raw,mask,mode) for mask,mode in sets)
        return cls(**vars(base),changes=changes)

    def save(self,file):
        values = {f'adapt_{i}_{k}':v for i,op in enumerate(self.changes) for k,v in vars(op).items()}
        with file.open('xb') as stream:
            np.savez_compressed(stream,**self.payload(),**values)

    @classmethod
    def load(cls,file,h):
        base = parent.Bank.load(file,h)
        with np.load(file,allow_pickle=False) as data:
            ops = tuple(Adaptation(**{f.name:data[f'adapt_{i}_{f.name}'] for f in fields(Adaptation)})
                        for i in range(6))
        return cls(**vars(base),changes=ops)


def advance(previous,base,prior,updated,local,phase,joint,teacher,aux,*,correct_old):
    """Re-evaluate the old ordering from B once per prefix. Never accumulate the same correction."""
    out = revision.advance(previous,updated,local,phase,joint,teacher,prior,'revision')
    k,initial_size = previous.shape[1],base.shape[1]
    new = out[:,k:]
    new[:] = loc.center(new+aux[:,k:])+new.max(1,keepdims=True)
    if correct_old:
        old = out[:,:initial_size]
        old[:] = loc.center(base+aux[:,:initial_size])+old.max(1,keepdims=True)
    return out


def infer(chain,states,f,*,controls=False,only=None):
    if controls:
        raise ValueError('Use frozen reference predictions')
    x = wave.project(f['observed_iq'])
    keys = ('phase_off','phase_old','rephase') if only is None else (only,)
    for j,(updated,_,local,distance,z,_,cross) in enumerate(band.stages(chain,states,f)):
        op = states[j][1]
        ph,joint = op.mappings[0].scores(x,cross[0])
        current = updated+ph.mean(0)+joint
        if not j:
            base,prior = current,updated.argmax(1)
            result = {key:base for key in keys}
            continue
        aux = op.changes[0].scores(x,cross[0])
        for key in keys:
            evidence = op.changes[1].scores(x,cross[0]) if key=='phase_old' else aux
            result[key] = advance(result[key],base,prior,updated,local,ph,joint,f['teacher_probs'],
                                  evidence,correct_old=key!='phase_off')
    if only is None:
        # Counterfactual starting point. Score identical C decisions against a strengthened B.
        result['phase_start'] = result['rephase'] if j else base+op.changes[0].scores(x,cross[0])
        for name,model in zip(HELD,op.changes[2:],strict=True):
            result[name] = model.scores(x,cross[0])
    return result,distance,current,z


def predict_one(chain,states,mapped,*,correct_old=True):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    key = 'rephase' if correct_old else 'phase_off'
    result,distance,raw,z = infer(chain,states,mapped,only=key)
    scores = result[key]
    h = chain[-1]
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]),
                correct_old=correct_old)

"""R28. Phase-invariant waveform kernels, one physical record per observation."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from . import scalr_local as loc, scalr_pressure as pressure
from .scalr_transfer import physical_folds


HELD = ('wave_old0','wave_joint0','wave_old1','wave_joint1')
NAMES = ('wave_plain','wave_old','wave_rank','wave',*HELD)
METRICS = ('old','joint',*HELD)


def project(iq):
    a = np.asarray(iq)
    if a.ndim!=3 or a.shape[1:]!=(2,256) or not np.isfinite(a).all():
        raise ValueError('Expected individual (2,256) records')
    z = a[:,0].astype(np.float64)+1j*a[:,1]
    norm = np.linalg.norm(z,axis=1,keepdims=True)
    if np.any(norm<=1e-12):
        raise ValueError('No usable waveform')
    return z/norm


def kernels(left,right):
    # Two projectors of rank one, on the same observed block. No batch normalization.
    def modulus(z):
        return np.abs(np.fft.fft(z,axis=1,norm='ortho'))
    return np.stack((np.abs(left@right.conj().T)**2,(modulus(left)@modulus(right).T)**2))


def fit_operators(grams,y,modes):
    c = int(y.max())+1
    A = np.eye(c)[y]
    k = len(y)//c
    M = A/k
    I = np.eye(len(y))
    center = I-1/len(y)
    residual = I-A@M.T
    weights,biases = [],[]
    for G in grams:
        # Common KRR for all identities. Only whitening gets an identity exclusion mask.
        ridge = solve(center@G@center+.1*I,center@A,assume_a='pos')
        weight,bias = [ridge],[(A-G@ridge).mean(0)]
        for mode in modes:
            select = (y<6) if 'old' in mode else np.ones(len(y),bool)
            if mode in HELD:
                select &= ~((y<6)&(y%2==int(mode[-1])))
            E = residual[select]
            S = E@G@E.T
            lam = np.trace(S)/(len(E)-len(np.unique(y[select])))
            if lam<=1e-12:
                raise ValueError('Missing within-device signal')
            W = I-E.T@solve(S+lam*np.eye(len(E)),E@G,assume_a='pos')
            U = G@W
            norm = np.diag(M.T@U@M)
            weight.append(2*W@M)
            bias.append(-norm+(np.diag(U)@M-norm)/(k-1))
        weights.append(weight)
        biases.append(bias)
    return np.array(weights),np.array(biases)


def evidence(grams,w,b):
    z = grams[:,None]@w+b[:,:,None,:]
    return z-z.mean(-1,keepdims=True)


@dataclass
class Wave:
    stage: str
    support: np.ndarray
    weights: np.ndarray
    bias: np.ndarray
    scale: np.ndarray

    @classmethod
    def append(cls,h,iq,previous):
        x = project(iq)
        if previous is not None:
            x = np.vstack((previous.support,x))
        if len(x)!=len(h.y) or (previous is None)!=(len(h.names)==6):
            raise ValueError('Wrong number of registered observations')
        g = kernels(x,x)
        val = np.empty((2,3,len(x),len(h.names)))
        for tr,te in physical_folds(h.y,h.ids):
            coef = fit_operators(g[:,tr][:,:,tr],h.y[tr],METRICS[:2])
            val[:,:,te] = evidence(g[:,te][:,:,tr],*coef)
        scale = np.sqrt((val**2).mean((2,3))).clip(min=1e-8)
        return cls(h.version,x,*fit_operators(g,h.y,METRICS),scale)

    def save(self,file):
        with open(file,'xb') as stream:
            np.savez_compressed(stream,**vars(self))

    @classmethod
    def load(cls,file,h):
        with np.load(file,allow_pickle=False) as z:
            if z['stage'].item()!=h.version or len(z['support'])!=len(h.y):
                raise ValueError('Waveform bank mismatched')
            return cls(h.version,z['support'],z['weights'],z['bias'],z['scale'])

    def evaluate(self,iq):
        g = kernels(project(iq),self.support)
        scores = evidence(g,self.weights,self.bias)
        norm = scores[:,:3]/self.scale[:,:,None,None]
        plain,old,joint = norm.mean(0)
        # Fixed weights, no full-data calibration or R25 in the transfer estimate.
        held = {name:.5*(scores[:,0]+scores[:,3+j]).mean(0) for j,name in enumerate(HELD)}
        return plain,.5*(plain+old),.5*(plain+joint),held


def fuse(scores,signal,change_gap):
    def rank(s,x):
        return loc.center(s+.5*x)+s.max(1,keepdims=True)
    result = np.column_stack([rank(scores[:,sub],signal[:,sub])
                              for sub in (slice(None,6),slice(6,None))])
    if change_gap:
        result[:,:6] += .25*np.tanh(loc._gap(signal))[:,None]
    return result


def infer(chain,policies,f):
    if len(chain)!=len(policies):
        raise ValueError('Unmatched stages')
    h = chain[-1]
    wave,committee,correction = policies[-1]
    if wave.stage!=h.version:
        raise ValueError('Different waveform state')
    features = {k:v for k,v in f.items() if k!='observed_iq'}
    out,dist,raw,z = pressure.infer(chain,[p[1] for p in policies],[p[2] for p in policies],features)
    base = out['pressure']
    if len(chain)==1:
        return {a:base for a in NAMES},dist,raw,z
    plain,old,joint,held = wave.evaluate(f['observed_iq'])
    return dict(wave_plain=fuse(base,plain,True),wave_old=fuse(base,old,True),
                wave_rank=fuse(base,joint,False),wave=fuse(base,joint,True),**held),dist,raw,z


def predict_one(chain,policies,mapped):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only one matched received record may be predicted')
    out,distance,raw,z = infer(chain,policies,mapped)
    h = chain[-1]
    score = out['wave']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

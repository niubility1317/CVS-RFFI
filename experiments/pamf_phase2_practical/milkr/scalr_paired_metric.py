"""SCALR R98. Shared residual geometry on registered records only.

Receiver state, class centers and all transforms are frozen before inference.
Candidate coordinates are always the original chronological roster columns.
"""
from dataclasses import dataclass, fields
import numpy as np
from scipy.linalg import solve

from . import scalr_rephase as phase, scalr_prism as prism
from . import scalr_pagr_fusion as pair
from .scalr_subband import gram as subband, normalize
from .scalr_wave import kernels as waveform, project


def angle_kernel(left, right, width):
    z = (abs(left[:, None]-right[None, :])/width)**2
    return (np.exp(-.5*z) + np.exp(-.125*z))*.5


def native(f):
    return prism.pamf(f)


def similarity(a, b):
    return prism.loc.affinity(a, b).mean(0)


@dataclass
class Metric:
    """Cosine in a shrunken within-identity metric, expressed in support coordinates."""
    weights: np.ndarray
    bias: np.ndarray
    remove: np.ndarray
    center: np.ndarray
    origin: np.ndarray
    step: np.ndarray

    @classmethod
    def fit(cls, g, labels, take):
        n, c = len(labels), int(labels.max())+1
        y = np.eye(c)[labels]
        if not np.all(y.sum(0) == y.sum(0)[0]) or n <= c:
            raise ValueError("Equal multiple physical supports required")
        if not take.any() or not np.array_equal(take, np.isin(labels, labels[take])):
            raise ValueError("Estimate using whole donor identities")
        m = y/y.sum(0)
        a = take.astype(float)/take.sum()
        # Donors define all nuisance directions and the centering origin. Every
        # registered identity, including held-out test identities, has a prototype.
        ix = np.flatnonzero(take)
        r = (np.eye(n)-y@m.T)[ix]
        sw = r@g@r.T
        df = len(ix)-len(np.unique(labels[take]))
        tau = .1*np.trace(sw)/df
        if not np.isfinite(tau) or tau <= 1.e-13:
            raise ValueError("Invalid within-device support scatter")
        remove = r.T@solve(sw+tau*np.eye(len(ix)), r, assume_a='pos')
        u = m-a[:, None]
        w = u-remove@(g@u)
        norm = np.sqrt(np.einsum('ij,ij->j', u, g@w).clip(1.e-12))
        w = w/norm
        center = a@g
        return cls(w, -center@w, remove, center, a, np.asarray(tau))

    def evidence(self, cross):
        # A unit self-kernel permits absolute, per-query distances without a
        # single query/query dot product. The scalar cancels in the z-score.
        diff = cross-self.center
        squared = 1.-2*cross@self.origin+self.center@self.origin
        squared -= ((diff@self.remove)*diff).sum(1)
        return (cross@self.weights+self.bias)/np.sqrt(squared.clip(1.e-12))[:,None]


@dataclass
class Domain:
    delays: np.ndarray
    window: np.ndarray
    lags: np.ndarray
    template: np.ndarray
    width: np.ndarray
    phase_train: np.ndarray
    compensated: np.ndarray
    aligned_metric: Metric
    pair_metric: Metric
    direct_metric: Metric

    @classmethod
    def fit(cls, x, y, take, physical, raw, paired):
        profile = phase.parent.Profile.fit(x[take])
        lags, template = phase.correlations(x[take], profile)
        u, w = phase.transform(x, profile, lags, template)
        i,j = np.triu_indices(len(y), 1)
        same = (y[i]==y[j]) & take[i] & take[j]
        width = np.asarray(max(float(np.median(abs(u[i[same]]-u[j[same]]))), 1.e-5))
        aligned = subband(w,w)[0]
        g = (physical+aligned)*.25 + angle_kernel(u,u,width)
        return cls(profile.delays, profile.window, lags, template, width, u, w,
                   Metric.fit(aligned, y, take), Metric.fit((g+paired)/3, y, take),
                   Metric.fit((g+raw)/3, y, take))

    def evidence(self, x, physical, raw, paired):
        u, w = phase.transform(x, phase.parent.Profile(self.delays,self.window),
                               self.lags,self.template)
        aligned = subband(w,self.compensated)[0]
        g = (physical+aligned)*.25 + angle_kernel(u,self.phase_train,self.width)
        return (self.aligned_metric.evidence(aligned),
                self.pair_metric.evidence((g+paired)/3),
                self.direct_metric.evidence((g+raw)/3))


def selections(y, old):
    """Two disjoint groups of original identities, never selected by their names."""
    original = y < old
    yield 'joint', np.ones_like(original)
    yield 'anchor', original
    for part in (0,1):
        retained = original & (y%2 != part)
        yield 'before'+str(part), retained
        yield 'after'+str(part), retained | ~original


def views(a,b):
    if not np.array_equal(a['observed_iq'], b['observed_iq']):
        raise ValueError("Both physical paths need the same received record")
    return project(a['observed_iq']), native(a), native(b)


def matrices(x,f,g,support):
    raw = similarity(f,support[1])
    neural = .5*(raw+similarity(g,support[2]))
    local = subband(x,support[0])[0]
    physical = waveform(x,support[0]).sum(0)+local
    return physical,raw,neural,local


ARMS = (*pair.ARMS,'direct','anchor','transfer','metric_old','metric_joint',
        'before0','after0','before1','after1')


def revise(base, corrected, fused, near):
    return normalize(base) + (normalize(corrected)+normalize(fused)+normalize(near))*.125


def labels(state):
    a,b = state.raw.methods[-1],state.restored.methods[-1]
    if (a.names != b.names or not np.array_equal(a.ids,b.ids) or not np.array_equal(a.y,b.y)
            or not np.array_equal(state.raw.waves[-1].support,state.restored.waves[-1].support)
            or len(set(a.ids)) != len(a.ids) or len(a.names) != len(set(a.names))):
        raise ValueError('Paired registration mismatch')
    return a.names, np.asarray(a.ids), a.y

@dataclass
class Transfer:
    base: pair.Dual
    spaces: dict
    enrolled: tuple

    @staticmethod
    def support(state):
        a,b = pair.Dual.support(state.raw,state.restored)
        return views(a, dict(b, observed_iq=a['observed_iq']))

    @classmethod
    def fit(cls, state, diagnostics=True):
        names,ids,y = labels(state)
        enrolled = cls.support(state)
        if not np.array_equal(y, np.repeat(np.arange(len(names)),5)):
            raise ValueError('Expected K5 registration in class order')
        raw = matrices(*enrolled,enrolled)[:3]
        spaces = {}
        for key,take in selections(y,state.raw.methods[0].features['teacher_probs'].shape[1]):
            if diagnostics or key=='joint':
                spaces[key] = Domain.fit(enrolled[0],y,take,*raw)
        return cls(state,spaces,enrolled)

    def append(self,names,a,b,y,ids,version):
        """Immutable append. Refit the shared metric on this prefix and refresh every center."""
        views(a,b)
        left = self.base.raw.append(names,a,y,ids,version='aligned/S0Q0/'+version)
        right = self.base.restored.append(names,b,y,ids,version='aligned/PGT2_F/'+version)
        return self.fit(pair.Dual.fit(left,right,False), diagnostics=False)

    def predict(self,a,b,original=None):
        x,f,g = views(a,b)
        y = self.base.raw.methods[-1].y
        physical,raw,paired,k = matrices(x,f,g,self.enrolled)
        if original is None:
            original = self.base.predict(a,b)[0]
        out = dict(original)
        near = k.reshape(len(k),-1,5).max(2)
        mean = original['mean']
        for key,space in self.spaces.items():
            aligned,combined,single = space.evidence(x,physical,raw,paired)
            if key=='joint':
                distance = np.sqrt(np.maximum(2-2*combined,0.))
                out['transfer'] = revise(mean,aligned,combined,near)
                out['direct'] = revise(original['raw'],aligned,single,near)
                out['metric_joint'] = combined
            elif key=='anchor':
                out['anchor'] = revise(mean,aligned,combined,near)
                out['metric_old'] = combined
            else:
                out[key] = normalize(aligned)+normalize(combined)+normalize(near)
        if out['transfer'].shape[1] != y.max()+1 or not np.isfinite(distance).all():
            raise ValueError("Inconsistent registered coordinates")
        return out,distance

    def predict_one(self,a,b):
        if len(a['observed_iq'])!=1 or len(b['observed_iq'])!=1:
            raise ValueError("Exactly one received observation required")
        scores,d = self.predict(a,b)
        h = self.base.raw.methods[-1]
        s = scores['transfer'][0]
        top = np.sort(s)
        p = np.exp(s-top[-1])
        p /= p.sum()
        return dict(classes=h.names,coordinate_version=h.version+'/transfer98',
                    scores=s.copy(),distances=d[0].copy(),raw=scores['raw'][0].copy(),
                    restored=scores['pagr'][0].copy(),margin=float(top[-1]-top[-2]),
                    group_margin=float(s[:6].max()-s[6:].max()) if len(s)>6 else None,
                    entropy=float(-p@np.log(p.clip(1.e-30))),
                    agree=bool(scores['raw'].argmax()==scores['pagr'].argmax()))

    def save(self,path):
        names,ids,y = labels(self.base)
        payload = dict(names=names,ids=ids,y=y,version=self.base.raw.methods[-1].version)
        for key,v in vars(self.spaces['joint']).items():
            if isinstance(v,Metric):
                payload.update({key+'_'+k:z for k,z in vars(v).items()})
            else:
                payload[key] = v
        with path.open('xb') as f:
            np.savez_compressed(f,**payload)

    @classmethod
    def load(cls,path,state):
        names,ids,y = labels(state)
        with np.load(path, allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or str(d['version'])!=state.raw.methods[-1].version):
                raise ValueError("Mismatched support prefix")
            def extract(k):
                if k.endswith('_metric'):
                    return Metric(*(d[k+'_'+f.name] for f in fields(Metric)))
                return d[k]
            domain = Domain(*(extract(f.name) for f in fields(Domain)))
        return cls(state,{'joint':domain},cls.support(state))

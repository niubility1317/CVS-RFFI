"""R100. Cross-identity steering profile plus heavy-tailed angular matching."""
from dataclasses import dataclass
import numpy as np

from . import scalr_rephase as phase
from .scalr_paired_metric import normalize


def refine(x, profile, lags, template, scatter):
    # One bounded Newton update to maximize z(omega) S z(omega)^H.
    initial, z = phase.transform(x,profile,lags,template)
    t = np.arange(x.shape[1])/profile.delays[0]
    first = (z*t)@scatter
    second = (z*t*t)@scatter
    slope = 2*((first*z.conj()).imag).sum(1)
    curvature = 2*(((second-first*t)*z.conj()).real).sum(1)
    step = np.divide(slope,curvature,out=np.zeros_like(slope),where=curvature>1e-9)
    return initial*np.exp(1j*step.clip(-.2,.2))


@dataclass
class Angular:
    delays: np.ndarray
    window: np.ndarray
    lags: np.ndarray
    template: np.ndarray
    scatter: np.ndarray
    center: np.ndarray
    width: np.ndarray
    counts: np.ndarray

    @classmethod
    def fit(cls,x,y,take):
        if not take.any() or not np.array_equal(take,np.isin(y,y[take])):
            raise ValueError('Use complete donor identities')
        profile = phase.parent.Profile.fit(x[take])
        lags,template = phase.correlations(x[take],profile)
        _,z = phase.transform(x[take],profile,lags,template)
        scatter = z.conj().T@z/len(z)
        angles = [phase.transform(x,profile,lags,template)[0],
                  refine(x,profile,lags,template,scatter)]
        i,j = np.triu_indices(len(y),1)
        ok = take[i]&take[j]&(y[i]==y[j])
        if not ok.any():
            raise ValueError('No within-identity support pair')
        a = np.stack(angles)
        width = np.median(abs(a[:,i[ok]]-a[:,j[ok]]),axis=1).clip(1e-5)
        labels = np.eye(int(y.max())+1)[y]
        return cls(profile.delays,profile.window,lags,template,scatter,a,width,labels/labels.sum(0))

    def evidence(self,x,*,initial=False):
        profile=phase.parent.Profile(self.delays,self.window)
        if initial:
            q = phase.transform(x,profile,self.lags,self.template)[0]
        else:
            q = refine(x,profile,self.lags,self.template,self.scatter)
        side = 0 if initial else 1
        dist = abs(q[:,None]-self.center[side])/self.width[side]
        # Empirical mixture over individual support records, not one pooled phase per TX.
        return np.log(.002+(1/(1+dist*dist))@self.counts)


def add_evidence(scores,local):
    return scores+.375*normalize(local)


@dataclass
class Steering:
    """A single deployable receiver state. Auxiliary projections are for masked comparisons."""
    parent: object
    spaces: dict

    @classmethod
    def fit(cls,parent,diagnostics=False):
        from .scalr_paired_metric import selections
        y = parent.base.raw.methods[-1].y
        x = parent.enrolled[0]
        spaces = {key:Angular.fit(x,y,take) for key,take in selections(y,6)
                  if key=='joint' or diagnostics}
        return cls(parent,spaces)

    def append(self,names,a,b,y,ids,version):
        return self.fit(self.parent.append(names,a,b,y,ids,version))

    def predict_one(self,a,b):
        from .scalr_wave import project
        out = self.parent.predict_one(a,b)
        likelihood = self.spaces['joint'].evidence(project(a['observed_iq']))
        scores = add_evidence(out['scores'][None],likelihood)[0]
        vals = np.sort(scores)
        p = np.exp(scores-vals[-1])
        p /= p.sum()
        out.update(scores=scores,coordinate_version=out['coordinate_version']+'/steer100',
                   margin=float(vals[-1]-vals[-2]),
                   group_margin=float(scores[:6].max()-scores[6:].max()) if len(scores)>6 else None,
                   entropy=float(-p@np.log(p.clip(1.e-30))),phase_log_match=likelihood[0])
        return out

    def save(self,path):
        from .scalr_paired_metric import labels
        names,ids,y = labels(self.parent.base)
        with path.open('xb') as f:
            np.savez_compressed(f,names=names,ids=ids,y=y,**vars(self.spaces['joint']),
                                version=self.parent.base.raw.methods[-1].version)

    @classmethod
    def load(cls,path,parent):
        from .scalr_paired_metric import labels
        from dataclasses import fields
        names,ids,y = labels(parent.base)
        with np.load(path,allow_pickle=False) as d:
            if (not np.array_equal(d['names'],names) or not np.array_equal(d['ids'],ids)
                    or not np.array_equal(d['y'],y) or str(d['version'])!=parent.base.raw.methods[-1].version):
                raise ValueError('Inconsistent steering prefix')
            state = Angular(*(d[v.name] for v in fields(Angular)))
        return cls(parent,{'joint':state})

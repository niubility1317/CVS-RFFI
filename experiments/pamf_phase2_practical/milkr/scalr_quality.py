"""R27: estimate reliability of each physical support by cross-identity agreement."""
from dataclasses import dataclass

import numpy as np
from scipy.linalg import solve

from . import scalr_local as loc
from . import scalr_resample as votes
from . import scalr_pressure as pressure
from .scalr_transfer import physical_folds

NAMES = ('scatter_q','center_q','fixed_q','quality')


def center_rows(x):
    return x-x.mean(1,keepdims=True)


def agreement(g,y):
    """A record is credible if same-class peers beat the closest rival, across views."""
    Y = np.eye(int(y.max())+1)[y]
    k = len(y)//Y.shape[1]
    peer = (g@(Y@Y.T-np.eye(len(y)))).diagonal(axis1=1,axis2=2)/(k-1)
    other = (g@Y/k-2*Y[None]).max(2)
    value = peer-other
    return (value/value.std(1,keepdims=True).clip(min=1e-8)).mean(0)


def credibility(g,y,ids):
    """Within-identity prediction of similarity to a held member, pooled across identities."""
    k = np.bincount(y)[0]
    if not np.array_equal(y,np.repeat(np.arange(y.max()+1),k)) or k<3:
        raise ValueError('Contiguous equal-shot classes with at least three observations required')
    predicted,observed = [],[]
    for tr,te in physical_folds(y,ids):
        rel = agreement(g[:,tr][:,:,tr],y[tr]).reshape(len(te),k-1)
        sim = g[:,te][:,:,tr].mean(0)[y[te,None]==y[tr][None,:]].reshape(len(te),k-1)
        predicted.append(center_rows(rel))
        observed.append(center_rows(sim))
    x,z = np.concatenate(predicted),np.concatenate(observed)
    denom = np.linalg.norm(x)*np.linalg.norm(z)
    if denom<1e-12:
        raise ValueError('Insufficient within-identity contrast')
    corr = float(np.sum(x*z)/denom)
    residual = center_rows(agreement(g,y).reshape(-1,k))
    return corr,np.tanh(residual/np.sqrt(np.mean(residual**2)).clip(min=1e-8)).ravel()


def solve_weighted(g,y,reliability,metric,center):
    """Per-view dual whitening plus heteroscedastic kernel ridge, with free intercept."""
    c = int(y.max())+1
    k = len(y)//c
    N = len(y)
    Y = np.eye(c)[y]
    w = reliability if center else np.ones(N)
    r = reliability if metric else np.ones(N)
    eye = np.eye(N)
    means = w[:,None]*Y/(w@Y)
    whiten_mean = r[:,None]*Y/(r@Y)
    E = np.sqrt(r[:,None])*(eye-Y@whiten_mean.T)
    eff = (means*means).sum(0)
    weights,intercepts = [],[]
    for gram in g:
        scatter = E@gram@E.T
        lam = np.trace(scatter)/np.sum(E*E)
        if lam<=1e-12:
            raise ValueError('Singular within-class contrast')
        W = eye-E.T@solve(scatter+lam*eye,E@gram,assume_a='pos')
        projected = gram@W
        norm = np.diag(means.T@projected@means)
        noise = (np.diag(projected)@means-norm)*eff/(1-eff)
        local = np.exp(-np.maximum(2-2*gram,0.))
        a = solve(local+.1*np.diag(1/w),np.column_stack((Y,np.ones(N))),assume_a='pos')
        b = a[:,:-1].sum(0)/a[:,-1].sum()
        weights.append(np.stack((2*W@means,a[:,:-1]-a[:,-1:]*b)))
        intercepts.append(np.stack((-norm+noise,b)))
    return np.stack(weights),np.stack(intercepts)


def fit_fold(g,y,ids):
    corr,delta = credibility(g,y,ids)
    mass = np.clip(corr,0.,.8)
    params = []
    for name in NAMES:
        alpha = .5 if name=='fixed_q' else mass
        w = 1+alpha*delta
        k = np.bincount(y)[0]
        w = (w.reshape(-1,k)/w.reshape(-1,k).mean(1,keepdims=True)).ravel()
        params.append(solve_weighted(g,y,w,name!='center_q',name!='scatter_q'))
    return corr, np.stack([t[0] for t in params]), np.stack([t[1] for t in params])


@dataclass
class Weights:
    version: str
    corr: np.ndarray
    weight: np.ndarray
    intercept: np.ndarray
    folds: np.ndarray

    @classmethod
    def fit(cls,h):
        vectors = loc.blocks(h.features)
        g = loc.affinity(vectors,vectors)
        ids = np.array(h.ids)
        idx = np.stack([train for train,_ in physical_folds(h.y,h.ids)])
        groups = [fit_fold(g[:,tr][:,:,tr],h.y[tr],ids[tr]) for tr in idx]
        return cls(h.version,*(np.stack(values) for values in zip(*groups)),idx)

    def save(self,file):
        with open(file,'xb') as stream:
            np.savez_compressed(stream,**vars(self))

    @classmethod
    def load(cls,file,h):
        with np.load(file,allow_pickle=False) as z:
            if z['version'].item()!=h.version:
                raise ValueError('Different coordinate version')
            return cls(h.version,z['corr'],z['weight'],z['intercept'],z['folds'])

    def scores(self,v,h):
        if h.version!=self.version:
            raise ValueError('Different support state')
        gram = loc.affinity(v,h.banks['joint'].vectors)
        z = np.zeros((len(self.folds),len(NAMES),len(v),len(h.names)))
        for fold,tr in enumerate(self.folds):
            g = gram[:,:,tr]
            matrix = np.stack((g,np.exp(-np.maximum(2-2*g,0.))),axis=1)
            # Fuse each view before allocating the next. No cross-query statistics.
            for a in range(len(NAMES)):
                alpha = self.weight[fold,a]*h.coef.reshape(6,2,1,1)
                b = self.intercept[fold,a]*h.coef.reshape(6,2,1)
                values = (matrix@alpha).sum((0,1)) + b.sum((0,1))
                z[fold,a] = center_rows(values)
        return z


def infer(chain,policies,f):
    h = chain[-1]
    v = loc.blocks(f)
    values,dist,raw = loc.point(h,f,v)
    if len(chain)==1:
        return {a:values['local_joint'] for a in NAMES},dist,raw,None
    estimator,pressure_state = policies[-1]
    if pressure_state.stage!=h.version:
        raise ValueError('Wrong support correction')
    prior = loc.point(chain[-2],f,v)[0]['local_joint']
    samples = estimator.scores(v,h)
    out = {}
    for j,name in enumerate(NAMES):
        result,z = votes.adjust(values['local_joint'],prior,raw,samples[:,j])
        score = result['resample']
        confidence = np.where(pressure_state.hard*z>=0,1.,1.-z*z)
        score[:,:prior.shape[1]] += (.5*(pressure_state.hard+pressure_state.soft)*confidence)[:,None]
        out[name] = score
    return out,dist,raw,z


def predict_one(chain,policies,mapped):
    if len(mapped['teacher_probs'])!=1 or len(policies)!=len(chain):
        raise ValueError('Single record and matched chain required')
    out,distance,raw,z = infer(chain,policies,mapped)
    h = chain[-1]
    score = out['quality']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(score)[0]),cohort_stability=None if z is None else float(z[0]))

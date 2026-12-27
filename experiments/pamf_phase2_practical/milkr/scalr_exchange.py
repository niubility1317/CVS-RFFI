"""R72. Two support maps, residual whitening and a shared discriminative distance."""
from dataclasses import dataclass, fields
import numpy as np
from scipy.linalg import solve

from . import scalr_rephase as core

parent,band,loc = core.parent,core.band,core.loc
NAMES = ('blend','exchange_rank','exchange_off','exchange_anchor','exchange')
DIAGNOSTICS = ('plain_old','plain_joint','kernel_old','kernel_joint','exchange_start')
DISTANCES = ('local','raw','white','embedding','combined')


def auxiliary(op,x,raw,*,training=False,parts=None):
    if training:
        phase,aligned = op.phase,op.aligned
    else:
        phase,aligned = core.transform(x,parent.Profile(op.delays,op.window),op.lags,op.template)
    g = core.kernels(phase,op.phase,raw,band.gram(aligned,op.aligned)[0],op.width)
    if training:
        return g.mean(0)
    evidence = band.normalize(core.wave.evidence(g,op.coef,op.bias))
    if parts is not None:
        combined=2*(.75*evidence[:,0]+.25*evidence[:,1])
        parts.append((combined[:4].mean(0),combined[4:].mean(0)))
    plain,whitened = 2*evidence.mean(0)
    return g.mean(0),plain,.75*plain+.25*whitened


@dataclass
class Geometry:
    weights: np.ndarray
    raw_norm: np.ndarray
    remove: np.ndarray
    projection: np.ndarray
    white_norm: np.ndarray
    ridge: np.ndarray
    prototypes: np.ndarray
    separation: np.ndarray

    @classmethod
    def fit(cls,gram,y,*,embedding_weight=1.):
        # Phi is implicit. G = Phi Phi^T, W = I - Phi^T A Phi shrinks within-ID residuals.
        Y = np.eye(int(y.max())+1)[y]
        M = Y/Y.sum(0)
        E = np.eye(len(y))-Y@M.T
        scatter = E@gram@E
        scale = np.trace(scatter)/(len(y)-Y.shape[1])
        if scale<=1e-12:
            raise ValueError('Need distinct supports with within-class variation')
        I = np.eye(len(y))
        A = E@solve(scatter+scale*I,E,assume_a='pos')
        W = I-A@gram
        K = gram@W
        K = (K+K.T)/2
        # Fit a regularized one-hot embedding, retaining the orthogonal residual for rejection.
        ridge = solve(K+.1*I,Y,assume_a='pos')
        ridge *= np.sqrt(embedding_weight)
        centers = M.T@K@ridge
        C = M.T@K@M
        P = C+centers@centers.T
        sep = np.sqrt(np.maximum(np.diag(P)[:,None]+np.diag(P)-2*P,0))
        np.fill_diagonal(sep,0.)
        return cls(M,np.diag(M.T@gram@M),A,W,np.diag(C),ridge,centers,sep)

    def distances(self,q):
        # Each component kernel has unit self-similarity. No query-to-query product.
        raw = 1+self.raw_norm-2*q@self.weights
        w = q@self.projection
        own = 1-((q@self.remove)*q).sum(1)
        white = own[:,None]+self.white_norm-2*w@self.weights
        z = w@self.ridge
        emb = ((z[:,None,:]-self.prototypes[None])**2).sum(2)
        return np.sqrt(np.maximum(np.stack((raw,white,emb,white+emb)),0.))


@dataclass
class Bank(parent.Bank):
    space_count=2
    changes: tuple
    spaces: tuple

    @classmethod
    def fit(cls,h,bank):
        base = parent.Bank.fit(h,bank)
        x,y = bank.support,h.y
        raw = band.gram(x,x)[0]
        old = y<h.features['teacher_probs'].shape[1]
        ops = tuple(core.Adaptation.fit(x,y,raw,mask,mode) for mask,mode in
                    ((np.ones(len(y),bool),'joint'),(old,'old')))
        a,b = [auxiliary(op,x,raw,training=True) for op in ops]
        return cls(**vars(base),changes=ops,spaces=(Geometry.fit(.5*(a+b),y),Geometry.fit(b,y)))

    def save(self,file):
        arrays = self.payload()
        for group in ('changes','spaces'):
            for j,op in enumerate(getattr(self,group)):
                arrays.update({f'{group}_{j}_{k}':v for k,v in vars(op).items()})
        with file.open('xb') as out:
            np.savez_compressed(out,**arrays)

    @classmethod
    def load(cls,file,h):
        base = parent.Bank.load(file,h)
        with np.load(file,allow_pickle=False) as data:
            def restore(group,kind):
                return tuple(kind(**{f.name:data[f'{group}_{j}_{f.name}'] for f in fields(kind)})
                             for j in range(cls.space_count if group=='spaces' else 2))
            return cls(**vars(base),changes=restore('changes',core.Adaptation),spaces=restore('spaces',Geometry))


def advance(previous,base,prior,updated,local,phase,joint,teacher,pooled,anchor,distance,name):
    if name not in NAMES:
        raise ValueError('Unknown two-map decision')
    if name=='exchange_anchor':
        pooled = anchor
    aux = .5*(pooled+anchor)
    out = core.advance(previous,base,prior,updated,local,phase,joint,teacher,aux,
                       correct_old=name!='exchange_off')
    if name=='blend':
        return out
    k,b = previous.shape[1],base.shape[1]
    metric = band.normalize(-distance**2)
    if name!='exchange_off':
        old = out[:,:b]
        old[:] = loc.center(old+.5*metric[:,:b])+old.max(1,keepdims=True)
    if name!='exchange_rank':
        i = np.arange(len(out))
        p = out[:,:k].argmax(1)
        q = k+out[:,k:].argmax(1)
        conflict = pooled.argmax(1)!=anchor.argmax(1)
        # Symmetric signed corrections. A negative vote favors the arriving cohort.
        vote = conflict*np.tanh(aux[i,p]-aux[i,q])
        vote += (p>=b)*np.tanh(metric[i,p]-metric[i,q])
        out[:,:k] += .5*vote[:,None]
    return out


def infer(chain,states,f,*,controls=False,only=None,diagnostics=None):
    if controls:
        raise ValueError('Use matched frozen R70 references')
    x = core.wave.project(f['observed_iq'])
    keys = NAMES if only is None else (only,)
    for j,(updated,_,local,distance,z,_,cross) in enumerate(band.stages(chain,states,f)):
        op = states[j][1]
        ph,joint = op.mappings[0].scores(x,cross[0])
        current = updated+ph.mean(0)+joint
        if not j:
            base,prior = current,updated.argmax(1)
            result = {key:base for key in keys}
            if len(chain)>1:
                continue
        a,pure_a,all_a = auxiliary(op.changes[0],x,cross[0])
        b,pure_b,all_b = auxiliary(op.changes[1],x,cross[0])
        dist = op.spaces[0].distances(.5*(a+b))
        if j:
            for key in keys:
                d = op.spaces[1].distances(b)[-1] if key=='exchange_anchor' else dist[-1]
                result[key] = advance(result[key],base,prior,updated,local,ph,joint,f['teacher_probs'],
                                      all_a,all_b,d,key)
    if only is None:
        result.update(plain_joint=pure_a,plain_old=pure_b,kernel_joint=all_a,kernel_old=all_b,
                      exchange_start=result['exchange'] if j else base+all_a)
    h = chain[-1]
    nearest = np.stack([distance[:,h.y==i].min(1) for i in range(len(h.names))],1)
    if diagnostics is not None:
        diagnostics.append(np.concatenate([nearest[None],dist]).astype(np.float32))
    return result,nearest,current,z,dist


def predict_one(chain,states,mapped,*,correct_old=True):
    if len(mapped['teacher_probs'])!=1 or len(mapped['observed_iq'])!=1:
        raise ValueError('Only a single observation is allowed')
    key = 'exchange' if correct_old else 'exchange_off'
    result,local,raw,z,dist = infer(chain,states,mapped,only=key)
    return single_result(chain,states,result[key],local,raw,z,dist,correct_old,
                         'whitened_kernel_plus_ridge_v1')


def single_result(chain,states,scores,local,raw,z,dist,correct_old,kind):
    h = chain[-1]
    winner = scores[0].argmax()
    d = dist[-1,0]
    rival = int(np.argmin(np.where(np.arange(len(d))==winner,np.inf,d)))
    sep = states[-1][1].spaces[0].separation
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=scores[0],
                raw_scores=raw[0],local_distances=local[0],
                group_gap=float(loc._gap(scores)[0]) if len(h.names)>6 else None,
                margin=float(loc._margin(scores)[0]),cohort_stability=None if z is None else float(z[0]),
                correct_old=correct_old,prototype_distances=d,prototype_rival=h.names[rival],
                prototype_gap=float(d[rival]-d[winner]),prototype_separation=float(sep[winner,rival]),
                prototype_kind=kind)

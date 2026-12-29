"""R20. Compare conditional identity scores to an R13 anchor, with a cohort trust region."""
from dataclasses import dataclass
import json

import numpy as np
from scipy.linalg import solve
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp

from . import scalr_persistence as r13
from .scalr_shared import unit, coordinates
from .scalr_transfer import physical_folds
from .scalr_incremental import _support
from .scalr_decoupled import _compose, _gap, _margin

ARMS = ('local_rank','local_gap','local_joint','local_history','local_full')
HELD = ('layer_old0','layer_joint0','layer_old1','layer_joint1')
OLD = 6
PAGR_PATHS = ('PGT2','PGT2_F','PGT2_W')
NEIGHBOR_PATHS = ('S0Q0','S1Q1',*PAGR_PATHS)


def blocks(f):
    """C4/C8 signature, identity, and complementary lower layers in the same source mapping."""
    v = coordinates(f)
    sig = v[:,[0,1,2,4,5,6]].reshape(len(v),-1)/np.sqrt(6)
    identity = v[:,[3,7]].reshape(len(v),-1)/np.sqrt(2)
    extras = []
    for key in ('t_emb','f_emb','fft','pa_local'):
        extras.append(unit(np.column_stack((f['C4_'+key][:,:64],f[key][:,:64]))))
    return np.stack([sig, np.pad(identity,((0,0),(0,256))),
                     *[np.pad(b,((0,0),(0,256))) for b in extras]],axis=1)


def affinity(left,right):
    return np.stack([a@b.T for a,b in zip(left.transpose(1,0,2),right.transpose(1,0,2))])


def derive(G,y,mode):
    """Identity shrinkage in dual space. Freeze one residual metric per branch."""
    c = int(y.max())+1
    k = len(y)//c
    Y = np.eye(c)[y]
    H = np.eye(len(y))-Y@Y.T/k
    take = (y<OLD) if 'old' in mode else np.ones(len(y),bool)
    if mode[-1].isdigit():
        take &= ~((y<OLD)&(y%2==int(mode[-1])))
    E = H[take]
    df = len(E)-len(np.unique(y[take]))
    if df<=0:
        raise ValueError('No within-class contrast')
    matrices, degrees = [], []
    for gram in G:
        scatter = E@gram@E.T
        reg = np.trace(scatter)/df
        if reg<=1e-12:
            raise ValueError('Degenerate within-class scatter')
        sub = solve(scatter+reg*np.eye(len(E)), E@gram, assume_a='pos')
        W = np.eye(len(y))-E.T@sub
        # The classifier below is fitted to all legal identities after fixing W.
        matrices.append(W)
        degrees.append(df)
    return np.stack(matrices),degrees


@dataclass
class Local:
    vectors: np.ndarray
    y: np.ndarray
    weight: np.ndarray
    bias: np.ndarray
    df: list

    @classmethod
    def fit(cls, vectors,y,mode):
        g = affinity(vectors,vectors)
        z,df = derive(g,y,mode)
        c = int(y.max())+1
        k = len(y)//c
        target = np.eye(c)[y]
        I = np.eye(len(y))
        center = I-np.ones_like(I)/len(y)
        weight,bias = [],[]
        for gram,op in zip(g,z):
            means = target/k
            projected = gram@op
            var = (np.diag(projected)@target-k*np.diag(means.T@projected@means))/(k-1)
            # Unbiased squared-radius correction plus local reconstruction fit.
            wb = 2*op@means
            bb = -np.diag(means.T@projected@means)+var/k
            local = np.exp(-np.maximum(2.-2*gram,0.))
            a = solve(center@local@center+.1*I,center@target,assume_a='pos')
            weight.append(np.stack((wb,a)))
            bias.append(np.stack((bb,(target-local@a).mean(0))))
        return cls(vectors,y,np.stack(weight),np.stack(bias),df)

    def predict(self, vectors):
        g = affinity(vectors,self.vectors)
        kernels = np.stack((g,np.exp(-np.maximum(2.-2*g,0.))),axis=1)
        values = kernels@self.weight+self.bias[:,:,None,:]
        values = values.transpose(2,3,0,1).reshape(len(vectors),-1,12)
        distance = 2-2*g.mean(0)
        return values-values.mean(1,keepdims=True),np.maximum(distance,0.)


def calibration(z,y):
    """Nonnegative shared score weights with equal old/new mass on physical held records."""
    scale = np.sqrt((z*z).mean((0,1))).clip(min=1e-6)
    a = z/scale
    c = z.shape[1]
    truth = np.eye(c)[y]
    mass = np.full(len(y),1/len(y)) if c==OLD else np.where(y<OLD,.5/(y<OLD).sum(),.5/(y>=OLD).sum())
    start = np.full(len(scale),2/len(scale))
    def risk(w):
        raw = a@w
        delta = w-start
        cost = mass@(logsumexp(raw,axis=1)-(raw*truth).sum(1))+.1*delta@delta
        grad = np.einsum('n,nc,ncd->d',mass,softmax(raw,axis=1)-truth,a)+.2*delta
        return cost,grad
    result = minimize(risk,start,jac=True,bounds=[(0,None)]*len(start),method='L-BFGS-B')
    if not result.success:
        raise ArithmeticError(result.message)
    return result.x/scale


def center(x):
    return x-x.max(1,keepdims=True)


def rms(x):
    return max(float(np.sqrt(np.mean(x*x))),1e-8)


@dataclass
class Step:
    names: tuple
    ids: tuple
    features: dict
    y: np.ndarray
    path: str
    version: str
    fixed: dict
    anchor: object
    banks: dict
    coef: np.ndarray
    scales: np.ndarray
    held_coef: np.ndarray

    @classmethod
    def register(cls,names,f,y,ids,path,version,fixed,chain):
        names = tuple(names)
        prev = chain[-1] if chain else None
        start = len(prev.names) if prev else 0
        if (len(set(names))!=len(names) or len(y)!=5*(len(names)-start) or len(names)<=start
                or (not prev and len(names)!=OLD) or (prev and (path!=prev.path or version==prev.version
                or names[:start]!=prev.names or prev.fixed!=fixed or set(map(str,ids)).intersection(prev.ids)))):
            raise ValueError('Wrong support or registration prefix')
        y,ids = _support(f,y,ids,start,5)
        anchor = r13.fit(f,f['z_id'],f['teacher_probs'],y,ids,fixed,
                         prev.anchor if prev else None,chain[0].anchor if chain else None)
        if prev:
            f = {key:np.concatenate((prev.features[key],v)) for key,v in f.items()}
            y = np.concatenate((prev.y,y))
            ids = prev.ids+ids
        vectors = blocks(f)
        z = np.empty((len(y),len(names),12))
        for tr,te in physical_folds(y,ids):
            z[te] = Local.fit(vectors[tr],y[tr],'joint').predict(vectors[te])[0]
        coef = calibration(z,y)
        held = z@coef
        scales = np.array([rms(_margin(held[:,:6])),
                           rms(_margin(held[:,6:])) if prev else 1.,
                           rms(_gap(held)) if prev else 1.])
        banks = {mode:Local.fit(vectors,y,mode) for mode in ('joint',*HELD)}
        # Constant readout on both transfer arms. No calibration from an excluded identity.
        held_coef = np.tile([.5,.5],6)/6
        return cls(names,ids,f,y,path,version,fixed,anchor,banks,coef,scales,held_coef)

    def save(self,file):
        payload = dict(names=self.names,ids=self.ids,y=self.y,version=self.version,path=self.path,
                       fixed=json.dumps(self.fixed),coef=self.coef,scales=self.scales,held_coef=self.held_coef)
        payload.update({'f_'+key:v for key,v in self.features.items()})
        for mode,bank in self.banks.items():
            for key in ('weight','bias','df'):
                payload[mode+'_'+key] = getattr(bank,key)
        with open(file,'xb') as fh:
            np.savez_compressed(fh,**payload)

    @classmethod
    def load(cls,file,chain):
        with np.load(file,allow_pickle=False) as raw:
            a = dict(raw)
        names,ids = tuple(a['names'].tolist()),tuple(a['ids'].tolist())
        path,version,fixed = a['path'].item(),a['version'].item(),json.loads(a['fixed'].item())
        prev = chain[-1] if chain else None
        cut = len(prev.y) if prev else 0
        if ((not prev and len(names)!=OLD) or (prev and (prev.path!=path or prev.fixed!=fixed
                or names[:len(prev.names)]!=prev.names or ids[:cut]!=prev.ids or cut>=len(ids)))):
            raise ValueError('Invalid replay chain')
        f = {k[2:]:v for k,v in a.items() if k.startswith('f_')}
        delta = {key:v[cut:] for key,v in f.items()}
        anchor = r13.fit(delta,delta['z_id'],delta['teacher_probs'],a['y'][cut:],ids[cut:],fixed,
                         prev.anchor if prev else None,chain[0].anchor if chain else None)
        x = blocks(f)
        banks = {m:Local(x,a['y'],a[m+'_weight'],a[m+'_bias'],a[m+'_df'].tolist()) for m in ('joint',*HELD)}
        return cls(names,ids,f,a['y'],path,version,fixed,anchor,banks,a['coef'],a['scales'],a['held_coef'])


def point(h,f,v,*,anchor_scores=None):
    evidence,distance = h.banks['joint'].predict(v)
    local = evidence@h.coef
    base = h.anchor.evaluate(f,f['z_id'],f['teacher_probs']) if anchor_scores is None else anchor_scores
    if len(h.names)==OLD:
        return {name:base['B_R'] for name in ARMS}, distance, local
    scores = base['parallel']
    core = h.anchor.core
    left = center(scores[:,:6])/core.ranks[0].s
    right = center(scores[:,6:])/core.ranks[1].s
    gap = _gap(scores)
    l = .75*left+.25*center(local[:,:6])/h.scales[0]
    r = .75*right+.25*center(local[:,6:])/h.scales[1]
    change = np.tanh(_gap(local)/h.scales[2])
    # A bounded local update can change the group only near the R13 boundary.
    g = gap+.25*change
    return dict(local_rank=_compose(l,r,gap),local_gap=_compose(left,right,g),
                local_joint=_compose(l,r,g),reference=_compose(left,right,gap)), distance, local


def maintain(now,previous,local):
    """Protect prior winners only on concordant historical evidence."""
    k = previous.shape[1]
    prev = previous.argmax(1)
    same = (now[:,:k].argmax(1)==prev) & (local[:,:k].argmax(1)==prev)
    convincing = np.tanh(_margin(previous))
    result = now.copy()
    adjusted = .75*center(now[:,:k])+.25*center(previous)
    result[:,:k] = (center(adjusted)+now[:,:k].max(1,keepdims=True)
                     +(.25*same*convincing)[:,None])
    return result


def infer(chain,f):
    v = blocks(f)
    for i,h in enumerate(chain):
        result,dist,local = point(h,f,v)
        if i:
            result['local_history'] = maintain(result.pop('reference'),prev_control,local)
            result['local_full'] = maintain(result['local_joint'],prev_main,local)
        prev_control = result['local_history']
        prev_main = result['local_full']
    for name in HELD:
        result[name] = chain[-1].banks[name].predict(v)[0]@chain[-1].held_coef
    return result,dist,local


def predict_one(chain,mapped):
    if len(mapped['teacher_probs'])!=1:
        raise ValueError('One observation required')
    out,distance,local = infer(chain,mapped)
    h = chain[-1]
    score = out['local_full']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=local[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(_gap(score)[0]) if len(h.names)>OLD else None,margin=float(_margin(score)[0]))

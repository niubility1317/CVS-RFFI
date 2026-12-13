"""Candidate coverage, local multiclass projection and previous-cohort contrasts."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp

from . import scalr_gain as g
from . import scalr_persistence as p
from . import scalr_decoupled as d
from .scalr_oneshot import extract

OLD = g.OLD
CONTROLS = ('URP','guard','stage_veto','r11','both_rank','r12','parallel')
LOCAL = ('pair2','pair3','pair5','pair_auto','isotropic','hetero','local','stable')
MEMORY = ('history_old','history_new','history','history_hard','full_raw','full')


def arms(k,n):
    if k!=5:
        raise ValueError('Shortlist requires K=5')
    if not n:
        return ('B_R',)
    return CONTROLS+LOCAL+(MEMORY if n>5 else MEMORY[2:])


def _order(z):
    return np.argsort(-z,axis=1,kind='stable')[:,:5]


def _take(z,idx):
    return np.take_along_axis(z,idx,axis=1)


def _sizes(scores,threshold):
    return np.clip((scores[:,0,None]-scores<=threshold).sum(1),2,5)


def _rms(z):
    return d._scale(z-z.mean(1,keepdims=True))


def distributions(pair,cross):
    """Unit-diagonal kernel. Shrink each trace toward pooled within-class variance."""
    rows = pair.class_rows
    k = rows.shape[1]
    grams = pair.gram[rows[:,:,None],rows[:,None,:]]
    norm = grams.mean((1,2))
    trace = np.trace(grams,axis1=1,axis2=2)
    var = (trace-k*norm)/(k-1)
    pooled = var.mean()
    if pooled<=0 or not np.isfinite(pooled):
        raise ValueError('No positive within-class spread')
    shrunk = ((k-1)*var+k*pooled)/(2*k-1)
    distance = np.maximum(1.-2*cross[:,rows].mean(2)+norm,0.)/(1.+1./k)
    return -distance/pooled,-distance/shrunk-np.log(shrunk/pooled)


def margins(pair,cross,idx):
    # Antisymmetry gives the least-squares projection of all pair differences
    # to a zero-mean local score by summing each row and dividing by set size.
    rows = np.zeros((len(idx),5,5))
    for a in range(4):
        for b in range(a+1,5):
            value = pair.margin(cross,idx[:,a],idx[:,b])
            rows[:,a,b],rows[:,b,a] = value,-value
    return rows


def projection(matrix,size):
    mask = np.arange(5)[None,:]<size[:,None]
    return (matrix*mask[:,None,:]).sum(2)/size[:,None]


def _mix(x,y,valid,k):
    # y indexes the original top five. A missed identity gives no rank gradient.
    keep = valid[np.arange(len(y)),y]
    if not keep.any():
        return np.zeros(x.shape[2]-1)
    root = x[keep,:,0]
    delta = x[keep,:,1:]-root[:,:,None]
    target = np.eye(5)[y[keep]]
    mask = valid[keep]
    def objective(w):
        z = root+delta@w
        active = np.where(mask,z,-np.inf)
        loss = (logsumexp(active,axis=1)-(z*target).sum(1)).sum()/len(y)
        grad = np.einsum('ij,ijk->k',softmax(active,axis=1)-target,delta)/len(y)
        return loss+w@w/(2*k),grad+w/k
    initial = np.zeros(delta.shape[2])
    opt = minimize(objective,initial,method='SLSQP',jac=True,
                   bounds=[(0.,1.)]*len(initial),options={'ftol':1e-10,'maxiter':150},
                   constraints={'type':'ineq','fun':lambda w:1.-w.sum(),'jac':lambda w:-np.ones_like(w)})
    if not opt.success or not np.isfinite(opt.x).all():
        raise FloatingPointError('Shortlist fit: '+opt.message)
    v = opt.x.clip(0.,1.)
    return v/max(1.,v.sum())


def _normalize(x,mask):
    center = np.sum(x*mask,1,keepdims=True)/mask.sum(1,keepdims=True)
    return np.where(mask,x-center,0.)


@dataclass(frozen=True)
class Fit:
    scales: np.ndarray
    weights: np.ndarray
    deleted: tuple

    def choose(self,columns,size):
        x = np.stack(columns,axis=2)/self.scales
        gap = x[:,:,1:]-x[:,:,:1]
        mask = np.arange(5)<size[:,None]
        def winner(w):
            return np.where(mask,x[:,:,0]+gap@w,-np.inf).argmax(1)
        raw = winner(self.weights)
        robust = raw.copy()
        for w in self.deleted:
            robust[raw!=winner(w)]=0
        return raw,robust


def _fit(columns,size,position,fold,k,stability=False):
    mask = np.arange(5)<size[:,None]
    scales = np.array([max(np.sqrt((_normalize(v,mask)**2).sum()/mask.sum()),1e-12) for v in columns])
    x = np.stack(columns,axis=2)/scales
    # If truth is outside the top five, give the row an empty candidate mask.
    valid = mask & (position<5)[:,None]
    target = position.clip(max=4)
    def solve(sel):
        return _mix(x[sel],target[sel],valid[sel],k)
    weights = solve(np.ones(len(size),bool))
    deleted = tuple(solve(fold!=j) for j in range(3)) if stability else ()
    return Fit(scales,weights,deleted)


def _memory(z,former,ratio):
    # Replace the contrast in the old prefix while retaining its current peak.
    if former is None:
        return z
    width = former.shape[1]
    result = z.copy()
    result[:,:width] = (former-former.max(1,keepdims=True))*ratio+z[:,:width].max(1,keepdims=True)
    return result


def _columns(base,idx,matrix,iso,hetero,prior,size):
    q = _take(base,idx)
    consensus = projection(matrix,size)
    v = _take(hetero,idx)
    return dict(pair_auto=(q,consensus),isotropic=(q,_take(iso,idx)),hetero=(q,v),
                local=(q,consensus,v),history=(q,_take(prior,idx)),
                full=(q,consensus,v,_take(prior,idx)))


def _promote(z,index):
    a = z.argmax(1)
    out = z.copy()
    i = np.arange(len(z))
    out[i,a],out[i,index] = z[i,index],z[i,a]
    return out


@dataclass(frozen=True)
class Group:
    threshold: float
    ratio: float
    fits: dict

    def evaluate(self,z,former,matrix,iso,hetero):
        idx = _order(z)
        q = _take(z,idx)
        size = _sizes(q,self.threshold)
        prior = _memory(z,former,self.ratio)
        columns = _columns(z,idx,matrix,iso,hetero,prior,size)
        result = {'history_hard':prior}
        for key,fit in self.fits.items():
            if key in ('pair2','pair3','pair5'):
                width = np.full(len(z),int(key[-1]))
                values = (q,projection(matrix,width))
            else:
                width,values = size,columns[key]
            raw,safe = fit.choose(values,width)
            def promoted(choice):
                return _promote(z,idx[np.arange(len(z)),choice])
            result[key] = promoted(raw)
            if key=='local':
                result['stable'] = promoted(safe)
            if key=='full':
                result['full_raw'] = result[key]
                result[key] = promoted(safe)
        return result,idx,size


def fit_group(z,former,y,fold,matrix,iso,hetero,k):
    idx = _order(z)
    q = _take(z,idx)
    drop = q[:,0]-z[np.arange(len(z)),y]
    # Empirical higher order statistic, capped at five candidates.
    rank = min(len(z),int(np.ceil((len(z)+1)*k/(k+1))))-1
    threshold = float(np.sort(drop)[rank])
    size = _sizes(q,threshold)
    ratio = 1. if former is None else _rms(z[:,:former.shape[1]])/_rms(former)
    prior = _memory(z,former,ratio)
    columns = _columns(z,idx,matrix,iso,hetero,prior,size)
    pos = np.where(idx==y[:,None],np.arange(5),5).min(1)
    fits = {key:_fit(values,size,pos,fold,k,key in ('local','full'))
            for key,values in columns.items()}
    for n in (2,3,5):
        width = np.full(len(z),n)
        fits['pair'+str(n)] = _fit((q,projection(matrix,width)),width,pos,fold,k)
    audit = dict(mean_size=float(size.mean()),held_hit=float((pos<size).mean()),
                 threshold=threshold,history_scale=ratio)
    for name,fit in fits.items():
        audit.update({f'{name}_{j}':float(t) for j,t in enumerate(fit.weights)})
    return Group(threshold,ratio,fits),audit


def _base_held(core,features,fixed):
    y,ids = core.source.y,np.asarray(core.source.ids)
    values = np.empty((len(y),OLD))
    def take(rows):
        return {key:v[rows] for key,v in features.items()}
    for train,held in g.ridge.folds(y,ids):
        ref = g.ridge.fit_B(take(train),y[train],ids[train],fixed=fixed)
        values[held] = ref.evaluate(take(held))[0][0]
    return values


def _previous(core,features,b):
    if core.anchor is None:
        return b,None
    l,h,_,_,loc,_,_,_ = p._inputs(core,features,b)
    return p._rerank(core,l,h,loc)[:2]


@dataclass(frozen=True)
class State:
    core: object
    audit: dict
    held: tuple
    previous: object = None
    models: tuple = ()

    @property
    def source(self):
        return self.core.source

    def evaluate(self,features,x,pred):
        return self.decisions(features)[0]

    def decisions(self,features):
        core = self.core
        if self.previous is None:
            return core.evaluate(features,None,None),None
        b = core.anchor.evaluate(features)[0][0]
        l,h,gaps,z,loc,_,w,cross = p._inputs(core,features,b)
        left,right,_,flip = p._rerank(core,l,h,loc)
        prob = core.models[2].probabilities(g.design(l,h,gaps,z,loc,w,flip))
        base,proposed = gaps['stage_veto'],gaps['r11']
        take = (base>=0)&(proposed<0)
        gate = np.where(g._credible(prob),proposed,base)
        out = {key:d._compose(l,h,v) for key,v in gaps.items()}
        out.update(both_rank=d._compose(left,right,base),
                   r12=d._compose(l,np.where(take[:,None],right,h),gate),
                   parallel=d._compose(left,right,gate))
        prior = _previous(self.previous,features,b)
        iso,hetero = distributions(core.geometry,cross)
        groups,diagnostic = [],[]
        for j,(scores,start) in enumerate(((left,0),(right,OLD))):
            sl = slice(start,start+scores.shape[1])
            matrix = margins(core.geometry,cross,_order(scores)+start)
            vals,idx,size = self.models[j].evaluate(scores,prior[j],matrix,iso[:,sl],hetero[:,sl])
            groups.append(vals)
            diagnostic.extend((idx+start,size[:,None]))
        a,c = groups
        for key in arms(5,core.source.count-OLD)[len(CONTROLS):]:
            if key=='history_old':
                v,t = a['history'],right
            elif key=='history_new':
                v,t = left,c['history']
            else:
                v,t = a[key],c[key]
            out[key] = d._compose(v,t,gate)
        return out,np.column_stack(diagnostic).astype(np.int16)


def fit(features,x,pred,y,ids,fixed,previous=None,anchor=None):
    if previous is None:
        core = g.fit(features,x,pred,y,ids,fixed)
        arms(core.source.k,0)
        return State(core,core.audit,(_base_held(core,features,fixed),None))
    if not np.array_equal(features['teacher_probs'],pred):
        raise ValueError('Mismatched support rows')
    src = g.adapt(previous.source.append(features,y,ids),anchor.source)
    merged = {j:np.concatenate((previous.core.features[j],v)) for j,v in features.items()}
    core,held = g.register(src,merged,anchor.source,fixed)
    l,h,_,loc,_,_,blocks = held
    left,right = p._rerank(core,l,h,loc)[:2]
    y = src.y
    old = y<OLD
    matrix = np.empty((len(y),5,5))
    iso = np.empty((len(y),src.count))
    hetero = np.empty_like(iso)
    fold = np.empty(len(y),int)
    for j,(rows,pair,cross) in enumerate(blocks):
        fold[rows] = j
        iso[rows],hetero[rows] = distributions(pair,cross)
        for use,scores,start in ((old,left,0),(~old,right,OLD)):
            subset = rows[use[rows]]
            matrix[subset] = margins(pair,cross[use[rows]],_order(scores[subset])+start)
    models,stats = [],{}
    for j,(sel,sl,start,scores) in enumerate(((old,slice(None,OLD),0,left),
                                                (~old,slice(OLD,None),OLD,right))):
        former = previous.held[j]
        prior = None
        if former is not None:
            # Existing rows have aligned held predictions. Incoming supports
            # were never seen by the previous readout and can be scored directly.
            prior = former
            if j==1:
                b = anchor.source.evaluate(features)[0][0]
                incoming = _previous(previous.core,features,b)[1]
                prior = np.concatenate((former,incoming))
            if len(prior)!=sel.sum():
                raise ValueError('Misaligned previous support cohort')
        model,audit = fit_group(scores[sel],prior,y[sel]-start,fold[sel],matrix[sel],
                                iso[sel,sl],hetero[sel,sl],src.k)
        models.append(model)
        stats.update({('old_' if j==0 else 'new_')+key:v for key,v in audit.items()})
    return State(core,dict(core.audit,shortlist=stats),(left[old],right[~old]),previous.core,tuple(models))

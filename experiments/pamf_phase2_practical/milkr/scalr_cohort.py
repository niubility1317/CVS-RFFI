"""R22: keep past ranking and admission as separate, support-cross-fitted decisions."""
from dataclasses import dataclass
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from . import scalr_local as loc
from .scalr_transfer import physical_folds
from .scalr_decoupled import _margin

NAMES = ('retained_rank','bidirectional','budgeted','cohort')


def subset(f, i):
    return {k:v[i] for k,v in f.items()}


def inner_step(f,y,ids,rule,chain,*,shots=4):
    """Internal validation on 3 or 4 physical rows per class; default reproduces K4."""
    old = chain[-1] if chain else None
    gain = loc.r13.gain
    if old is None:
        source = gain.ridge.fit_B(f,y,ids,fixed=rule)
        anchor = loc.r13.State(gain.State(source,f,gain.metric(source)[0],dict(query_fit=False)),{})
    else:
        anchor = loc.r13.fit(f,f['z_id'],f['teacher_probs'],y,ids,rule,old.anchor,chain[0].anchor)
        f = {k:np.concatenate((old.features[k],v)) for k,v in f.items()}
        y = np.concatenate((old.y,y))
        ids = old.ids+tuple(ids)
    v = loc.blocks(f)
    count = int(y.max())+1
    if shots not in (3,4) or len(y)!=shots*count or not np.all(np.bincount(y)==shots):
        raise ValueError('Wrong number of inner training rows per class')
    z = np.empty((len(y),count,12))
    for tr,te in physical_folds(y,ids):
        z[te] = loc.Local.fit(v[tr],y[tr],'joint').predict(v[te])[0]
    coef = loc.calibration(z,y)
    held = z@coef
    scales = np.array([loc.rms(_margin(held[:,:6])),
                       loc.rms(_margin(held[:,6:])) if old else 1.,
                       loc.rms(loc._gap(held)) if old else 1.])
    return loc.Step(tuple(range(count)),tuple(ids),f,y,'fold','support',rule,anchor,
                    {'joint':loc.Local.fit(v,y,'joint')},coef,scales,np.empty(0))


def held_scores(chain):
    last = chain[-1]
    y,ids = last.y,np.array(last.ids)
    size = [len(h.names) for h in chain]
    current = np.zeros((len(y),size[-1]))
    local = np.zeros_like(current)
    reference = np.zeros_like(current)
    previous = np.zeros((len(y),size[-2]))
    for tr,te in physical_folds(y,ids):
        folds = []
        start = 0
        q = subset(last.features,te)
        v = loc.blocks(q)
        for count in size:
            ix = tr[(y[tr]>=start)&(y[tr]<count)]
            step = inner_step(subset(last.features,ix),y[ix],ids[ix],last.fixed,folds)
            folds.append(step)
            values,_,raw = loc.point(step,q,v)
            if count==size[-1]:
                current[te],reference[te] = values['local_joint'],values['reference']
                local[te] = raw
            elif count==size[-2]:
                previous[te] = values['local_joint']
            start = count
    return current,reference,local,previous


def design(base,reference,local,previous):
    cut = previous.shape[1]
    a,b = base[:,:cut],base[:,cut:]
    p = a.argmax(1)
    q = b.argmax(1)+cut
    idx = np.arange(len(p))
    gap = base[idx,p]-base[idx,q]
    alt = np.tanh((local[idx,p]-local[idx,q])/3.)
    same = previous.argmax(1)==p
    support = (local[:,:cut].argmax(1)==p) & same
    confidence = np.tanh(_margin(previous)/(.2 if cut==6 else 1.))
    x = np.column_stack((np.ones(len(p)),p<6,alt,confidence*same,confidence*support,
                         np.tanh(_margin(a)),np.tanh(_margin(b)),
                         np.tanh(reference[idx,p]-reference[idx,q])))
    return gap, x, p, q


def rank_history(base,local,previous):
    # Preserve the peak, adjust conditional identities only. Group admission is handled below.
    k = previous.shape[1]
    old = base[:,:k]
    prior = loc.center(previous)/(.2 if k==6 else 1.)
    support = local[:,:k]
    agree = (support.argmax(1)==prior.argmax(1)) | (old.argmax(1)==prior.argmax(1))
    weight = (.25*agree)[:,None]
    z = base.copy()
    z[:,:k] = loc.center((1-weight)*loc.center(old)+weight*prior)+old.max(1,keepdims=True)
    return z


@dataclass
class Policy:
    w: np.ndarray
    cap: float
    valid: int
    displaced: int
    blocked: int
    eligible: int

    @classmethod
    def fit(cls,chain):
        y = chain[-1].y
        now,ref,local,prev = held_scores(chain)
        cut = prev.shape[1]
        ranked = rank_history(now,local,prev)
        gap,x,p,q = design(ranked,ref,local,prev)
        past = (prev.argmax(1)==y) & (y<cut)
        # Only a correct within-cohort winner can be gained or lost by crossing the boundary.
        left, right = y==p,y==q
        keep = left | right
        weight = np.where(y<6,.5/30,.5/(len(y)-30))*keep
        weight *= np.where(past,2.,1.)
        if weight.sum()<=0:
            raise ValueError('No recoverable held identities')
        weight /= weight.sum()
        def risk(w):
            u = 2*gap+x@w
            value = weight@(np.logaddexp(0,u)-left*u)+.1*w@w
            grad = x.T@(weight*(expit(u)-left))+.2*w
            return value,grad
        fit = minimize(risk,np.zeros(x.shape[1]),jac=True,method='L-BFGS-B')
        if not fit.success:
            raise ArithmeticError(fit.message)
        delta = .5*np.tanh(x@fit.x)
        # Do not sacrifice a newly correct held winner to achieve the historical bonus.
        exposed = right & (gap<0) & (delta>0)
        cap = min(1.,float(np.min(-gap[exposed]/delta[exposed]))*.99) if exposed.any() else 1.
        return cls(fit.x,cap,int(keep.sum()),int((past & (gap<0)).sum()),
                   int((right & (gap>=0)).sum()),int(exposed.sum()))

    def apply(self,now,reference,local,prev):
        ranked = rank_history(now,local,prev)
        gap,x,_,_ = design(ranked,reference,local,prev)
        delta = .5*np.tanh(x@self.w)
        def shift(scores,change):
            z = scores.copy()
            z[:,:prev.shape[1]] += change[:,None]
            return z
        limited = np.minimum(delta,0.)+self.cap*np.maximum(delta,0.)
        return dict(retained_rank=ranked,bidirectional=shift(ranked,delta),
                    budgeted=shift(now,limited),cohort=shift(ranked,limited))


def infer(chain,policies,f):
    v = loc.blocks(f)
    step = chain[-1]
    values,dist,raw = loc.point(step,f,v)
    if len(chain)==1:
        return {a:values['local_joint'] for a in NAMES},dist,raw
    previous = loc.point(chain[-2],f,v)[0]['local_joint']
    return policies[-1].apply(values['local_joint'],values['reference'],raw,previous),dist,raw


def save(file,policy,version):
    with open(file,'xb') as stream:
        np.savez(stream,version=version,**vars(policy))


def load(file,version):
    with np.load(file,allow_pickle=False) as z:
        if z['version'].item()!=version:
            raise ValueError('Different support stage or sensor path')
        return Policy(z['w'],*(z[k].item() for k in ('cap','valid','displaced','blocked','eligible')))


def predict_one(chain,policies,mapped):
    if len(mapped['teacher_probs'])!=1 or len(chain)!=len(policies):
        raise ValueError('Expected one observation and one policy per stage')
    values,distance,raw = infer(chain,policies,mapped)
    h = chain[-1]
    score = values['cohort']
    return dict(classes=h.names,path=h.path,coordinate_version=h.version,scores=score[0],
                raw_scores=raw[0],local_distances=np.array([distance[0,h.y==i].min() for i in range(len(h.names))]),
                group_gap=float(loc._gap(score)[0]) if len(h.names)>6 else None,margin=float(_margin(score)[0]))

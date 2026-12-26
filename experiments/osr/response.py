"""Cross-day matching using the response of a frozen PAMF to symmetric frequency shifts."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit, softmax

from .expansion import cycle, mixture, innovation, advance
from .gallery import views
from .preamble import align

VERSION = 'osr-frequency-response-1'
PRIMARY = 'response_update'
ARMS = ('ordinary','aligned','ordinary_freq','aligned_freq','response_freq',
        'ordinary_update','aligned_update','response_update')
DELTA = 2*np.pi/(16*256)


def intervention(iq):
    """Remove the observed slope, then use the same signed displacement on every packet."""
    _,theta = align(iq)
    t = np.arange(256)
    x = iq[:,0].astype(np.float64)+1j*iq[:,1]
    centered = x*np.exp(-1j*theta[:,None]*t/20)
    def shift(d):
        y = centered*np.exp(1j*d*t)
        return np.stack((y.real,y.imag),axis=1).astype(np.float32)
    return theta,shift(0.),shift(DELTA),shift(-DELTA)


def extract(iq,encoder):
    # Keep the original 21 views for the held r08 comparator; fits only use the PAMF views.
    theta,neutral,plus,minus = intervention(iq)
    ordinary = views(*encoder(iq))
    aligned = views(*encoder(neutral))
    response = views(*encoder(plus))-views(*encoder(minus))
    # Zero response is possible for a frequency-invariant branch.
    response /= np.maximum(np.linalg.norm(response,axis=2,keepdims=True),1e-6)
    meta = np.zeros((len(iq),1,320))
    meta[:,0,0] = theta
    return np.concatenate((ordinary,cycle(iq),aligned,response,meta),axis=1).astype(np.float32)


def measurements(q,x):
    def group(idx):
        bank = x[:,:,idx].astype(np.float64)
        v = np.einsum('nvd,ckvd->nckv',q[:,idx].astype(np.float64),bank,optimize=True)
        avg = v.mean(2)
        scatter = np.maximum(0.,1.-np.sum(bank.mean(1)**2,axis=2))
        return np.concatenate([avg,v.max(2),(1.-avg)/(.03+scatter)],axis=2)
    phase = q[:,-1,0].astype(np.float64)[:,None,None]-x[None,:,:,-1,0]
    gaps = abs(np.angle(np.exp(1j*phase)))
    g = np.log(gaps+1e-4)
    freq = np.stack((g.min(2),g.mean(2),np.median(g,axis=2)),axis=2)
    parts = [group(slice(0,16)),group(slice(21,37))]
    if x.shape[2]==54:
        parts.append(group(slice(37,53)))
    return np.concatenate([*parts,freq],axis=2),np.median(gaps,axis=2)


def optimize_pair(z,ix,true,weight):
    d = z.shape[-1]
    sub = z[:,:,ix]
    mu,sd = sub.mean((0,1)),np.maximum(sub.std((0,1)),1e-5)
    design = (sub-mu)/sd
    def loss(t):
        score = design@t[:-1]+t[-1]
        cost = np.sum(weight*np.logaddexp(0.,np.where(true,-score,score)))+.005*(t[:-1]@t[:-1])
        grad = weight*(expit(score)-true)
        return cost,np.r_[np.einsum('nc,ncd->d',grad,design)+.01*t[:-1],grad.sum()]
    fit = minimize(loss,np.zeros(len(ix)+1),method='L-BFGS-B',jac=True)
    if not fit.success:
        raise RuntimeError(fit.message)
    w = np.zeros(d+1)
    w[ix] = fit.x[:-1]/sd
    w[-1] = fit.x[-1]-w[ix]@mu
    return w,dict(features=len(ix),iterations=fit.nit,start=float(np.log(2)),end=float(fit.fun))


def fit_linear(z,y):
    n,c,d = z.shape
    true = y[:,None]==np.arange(c)
    weight = np.where(true,.5,.5/(c-1))/n
    plain,neutral,response,freq = np.split(np.arange(d),[48,96,144])
    arms = (plain,neutral,np.r_[plain,freq],np.r_[neutral,freq],np.r_[neutral,response,freq])
    table,diagnostic = [],{}
    for name,ix in zip(ARMS[:5],arms,strict=True):
        w,info = optimize_pair(z,ix,true,weight)
        table.append(w)
        diagnostic[name] = info
    return dict(table=np.stack(table)),diagnostic


def episodes(x,rx,day,y,measure=measurements):
    if len(rx)!=1728 or set(rx)!={1,3,4,6} or set(day)!={1,2,3} or set(y)!=set(range(6)):
        raise ValueError('Expected four training receivers with three days and six identities')
    tasks,labels,gaps = [],[],[]
    for r in np.unique(rx):
        for d in np.unique(day):
            ref = np.stack([np.flatnonzero((rx==r)&(day==d)&(y==i)) for i in range(6)])
            q = np.flatnonzero((rx==r)&(day!=d))
            if ref.shape!=(6,24) or len(q)!=288:
                raise ValueError('Unbalanced source cells')
            for start in (0,5):
                z,gap = measure(x[q],x[ref[:,start:start+5]])
                tasks.append(z)
                gaps.append(gap)
                labels.append(y[q])
    return np.concatenate(tasks),np.concatenate(labels),np.concatenate(gaps)


def source_fit(x,rx,day,y):
    z,target,_ = episodes(x,rx,day,y)
    return fit_linear(z,target)


def logits(q,x,params):
    z,gap = measurements(q,x)
    table = params['table']
    return np.moveaxis(z@table[:,:-1].T+table[:,-1],-1,0),gap


class Response:
    version,arms,depth,width = VERSION,ARMS,54,148
    predict = staticmethod(logits)
    required = ('table',)

    def __init__(self,x,counts,cuts,params):
        self.x,self.counts,self.cuts,self.params = x,counts,cuts,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,cls.depth,320) or not len(batch):
            raise ValueError('Expected five response descriptors per device')
        if previous is None:
            if params is None or params['table'].shape!=(5,cls.width):
                raise ValueError('Frozen response comparator required')
            x,counts,cuts = batch.copy(),[],[]
        else:
            if params is not None:
                raise ValueError('Source remains fixed')
            x = np.concatenate([previous.x,batch])
            params,counts,cuts = previous.params,previous.counts,previous.cuts.tolist()
        held = np.concatenate([cls.predict(x[:,i],np.delete(x,i,axis=1),params)[0] for i in range(5)],axis=1)
        stats = [np.quantile(mixture(h),.05) for h in held]
        for h in held[2:]:
            if counts:
                last = counts[-1]
                old = h[np.tile(np.arange(len(x))<last,5)]
                stats.append(np.quantile(innovation(old,last)[0],.98,method='higher'))
            else:
                stats.append(0.)
        return cls(x,counts+[len(x)],np.array(cuts+[stats]),params)

    def scores(self,q):
        heads,gaps = self.predict(q,self.x,self.params)
        scores = [mixture(h)-self.cuts[-1,j] for j,h in enumerate(heads)]
        for j in (2,3,4):
            for i,n in enumerate(self.counts):
                h = heads[j,:,:n]
                now = mixture(h)-self.cuts[i,j]
                if not i:
                    guard = now
                else:
                    gain,win = innovation(h,self.counts[i-1])
                    guard = advance(guard,now,win,gain-self.cuts[i,j+3],'conditional')
            scores.append(guard)
        return np.column_stack(scores),np.column_stack((gaps,*heads))

    def verify_one(self,feature,candidate,arm=None):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unknown candidate')
        s,ev = self.scores(feature[None])
        ix = self.arms.index(self.arms[-1] if arm is None else arm)
        h = ev.reshape(6,len(self.x))[1+(ix if ix<5 else ix-3)]
        known = float(expit(mixture(h[None])[0]))
        hit = known*float(softmax(h)[candidate])
        margin = float(s[0,ix])
        return dict(candidate=int(candidate),accepted=margin>=0,margin=margin,version=self.version,
                    proxy=dict(correct=hit,wrong=known-hit,unknown=1-known),evidence=h.tolist())

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=self.version,support=self.x,counts=self.counts,cuts=self.cuts,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=cls.version or f['counts'][-1]!=len(f['support']) or f['table'].shape!=(5,cls.width):
                raise ValueError('Wrong response snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],{k:f[k] for k in cls.required})

"""Source-estimated oscillator drift and class competition at enrollment."""
from pathlib import Path

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax

from .expansion import advance, innovation, mixture
from .exposure import evaluate
from .preamble import align, features
from .transfer import relations

VERSION = 'osr-drift-1'
ARMS = ('offset_update','frequency','constant','density','agreement','density_update',
        'agreement_update','omit_update')
PRIMARY = 'agreement_update'
HZ = 25e6/(20*2*np.pi)


def wrap(x):
    return (x+np.pi)%(2*np.pi)-np.pi


def measure(iq):
    z,slope = align(iq)
    t = z[:,20:180].reshape(-1,8,20)
    phase = np.angle((t*t.mean(1,keepdims=True).conj()).sum(2))
    # Orthogonal projection removes residual intercept and linear trend.
    phase -= phase.mean(1,keepdims=True)
    dt = np.arange(8)-3.5
    phase -= (phase@dt)[:,None]*dt/42.
    return wrap(slope),np.sum(phase**2,axis=1)/(6*42)


def logpdf(diff,v):
    # Student-t with 4 df; normalization constant cancels in ratios.
    return -.5*np.log(v)-2.5*np.log1p(diff**2/(4*v))


def fit_variance(errors,fixed,design,start):
    def nll(l):
        parts = np.exp(l)*design
        v = fixed+parts.sum(1)
        gradient = (.5-2.5*errors**2/(4*v+errors**2))/v
        return -logpdf(errors,v).mean(),(parts*gradient[:,None]).mean(0)
    r = minimize(nll,np.log(start),jac=True,method='L-BFGS-B',bounds=[(-24.,6.)]*len(start))
    if not r.success:
        raise RuntimeError(r.message)
    return np.exp(r.x)


def source_fit(iq,rx,day,y):
    if len(rx)!=1728 or set(rx)!={1,3,4,6} or set(day)!={1,2,3} or set(y)!=set(range(6)):
        raise ValueError('Unexpected oscillator training scope')
    order = np.lexsort((y,day,rx))
    keys = np.stack((rx,day,y),1)[order].reshape(4,3,6,24,3)
    if not (keys==keys[:,:,:,:1]).all():
        raise ValueError('Unbalanced device day cells')
    theta,q = (a[order].reshape(4,3,6,24) for a in measure(iq))
    lo,hi = np.triu_indices(24,1)
    within = wrap(theta[...,lo]-theta[...,hi]).ravel()
    noise = (q[...,lo]+q[...,hi]).ravel()
    a,b = fit_variance(within,0.,np.column_stack((noise,np.full_like(noise,2.))),[1.,1e-5])
    # Weighted circular day centers, no use of held receiver or novel-device measurements.
    w = 1/(a*q+b)
    centers = np.angle(np.sum(w*np.exp(1j*theta),axis=-1))
    scale = 1/w.sum(-1)
    i,j = np.triu_indices(3,1)
    shifts = wrap(centers[:,i]-centers[:,j])
    fixed = (scale[:,i]+scale[:,j]).ravel()
    drift, = fit_variance(shifts.ravel(),fixed,np.ones((shifts.size,1)),[1e-4])
    common = np.angle(np.mean(np.exp(1j*shifts),axis=-1))
    residual = wrap(shifts-common[:,:,None])
    def rms(x):
        return float(HZ*np.sqrt(np.mean(x*x)))
    diag = dict(within_pairs=within.size,day_pairs=shifts.size,
                nominal_packet_scale_hz=float(HZ*np.sqrt(np.median(q))),
                fitted_packet_scale_hz=float(HZ*np.sqrt(np.median(a*q+b))),
                packet_floor_hz=float(HZ*np.sqrt(b)),quality_multiplier=float(a),
                day_scale_hz=float(HZ*np.sqrt(drift)),day_rms_hz=rms(shifts),
                common_day_rms_hz=rms(common),centered_day_rms_hz=rms(residual),
                day_center_noise_hz=float(HZ*np.sqrt(np.mean(fixed))),
                day_abs_median_hz=float(HZ*np.median(abs(shifts))))
    return np.array([a,b,drift,np.median(a*q+b)]),diag


def distribution(theta,quality,omega,q,model,constant=False):
    a,b,drift,typical = model
    w = 1/(a*q+b) if not constant else np.full_like(q,1/typical)
    mu = np.angle(np.sum(w*np.exp(1j*omega),axis=1))
    v = drift+1/w.sum(1)+(a*quality[:,None]+b if not constant else typical)
    diff = wrap(theta[:,None]-mu)
    return diff,v,mu


def evidence(q,x,params):
    c,k = x.shape[:2]
    theta,quality = measure(q[:,-2:])
    omega,noise = (a.reshape(c,k) for a in measure(x[:,:,-2:].reshape(-1,2,320)))
    ctrl,exposed = evaluate(relations(q[:,:21],x[:,:,:21]),params)
    gaps = np.log(1e-4+abs(np.angle(np.exp(1j*(theta[:,None,None]-omega)))))
    v = np.stack((gaps.min(2),gaps.mean(2),np.median(gaps,axis=2),ctrl,exposed),axis=2)
    # Same coefficients as r11, with inactive terms removed.
    base,offset = [v@w[[0,1,2,9,10]]+w[-1] for w in params['coeff'][3:5]]
    a,b,d,_ = params['variance']
    diff,var,mu = distribution(theta,quality,omega,noise,params['variance'])
    constant,fixed,_ = distribution(theta,quality,omega,noise,params['variance'],True)
    lp = logpdf(diff,var)
    constant_lp = logpdf(constant,fixed)
    center = np.angle(np.mean(np.exp(1j*mu)))
    between = np.mean(wrap(mu-center)**2)
    bg = logpdf(wrap(theta-center),between+d+a*quality+b)
    llr = lp-bg[:,None]
    # Pure association: neutral if every candidate fits the observed offset equally well.
    return np.stack((offset,llr,base+constant_lp,base+llr,base+lp)),lp,constant_lp,diff/np.sqrt(var)


def normalized(rows):
    h,lp,fixed,_ = rows
    scores = np.stack([mixture(v) for v in h],axis=1)
    scores[:,2] -= mixture(fixed)
    scores[:,4] -= mixture(lp)
    return scores


def null_increase(h,n):
    # Each old pseudo-probe is compared with the newly added block vs the remaining old classes.
    c = h.shape[1]
    y = np.arange(len(h))%c
    old = y<n
    competitors = h[old,:n][np.arange(n)!=y[old,None]].reshape(-1,n-1)
    return mixture(h[old,n:])-mixture(competitors)


class Drift:
    def __init__(self,x,counts,cuts,params):
        self.x,self.counts,self.cuts,self.params = x,counts,cuts,params

    @classmethod
    def register(cls,batch,previous=None,params=None):
        if batch.ndim!=4 or batch.shape[1:]!=(5,23,320) or not len(batch):
            raise ValueError('Expected C x 5 x 23 x 320 observations')
        if previous is None:
            if params is None or len(batch)<2:
                raise ValueError('Need frozen source model and at least two identities')
            x,counts,cuts = batch.copy(),[],[]
        else:
            if params is not None:
                raise ValueError('No source update after enrollment')
            params,counts,cuts = previous.params,previous.counts,previous.cuts.tolist()
            x = np.concatenate([previous.x,batch])
        folds = [evidence(x[:,i],np.delete(x,i,axis=1),params) for i in range(5)]
        cut = list(np.quantile(np.concatenate([normalized(z) for z in folds]),.05,axis=0))
        h = np.concatenate([z[0] for z in folds],axis=1)
        if counts:
            n = counts[-1]
            past = np.tile(np.arange(len(x))<n,5)
            change = [innovation(h[j,past],n)[0] for j in [0,3,4]]
            change.append(null_increase(h[4],n))
            cut += [np.quantile(v,.98,method='higher') for v in change]
        else:
            cut += [0.]*4
        return cls(x,counts+[len(x)],np.array(cuts+[cut]),params)

    def scores(self,q):
        full = evidence(q,self.x,self.params)
        h,lp,fixed,z = full
        for i,n in enumerate(self.counts):
            # Density background depends on enrollment. Reconstruct prior density exactly.
            if n<len(self.x):
                past = evidence(q,self.x[:n],self.params)
            else:
                past = full
            now = normalized(past)-self.cuts[i,:5]
            cur = now[:,[0,3,4,4]]
            if i==0:
                guards = cur
            else:
                staged = []
                for k,j in enumerate((0,3,4,4)):
                    delta,win = innovation(past[0][j],self.counts[i-1])
                    staged.append(advance(guards[:,k],cur[:,k],win,delta-self.cuts[i,5+k],'conditional'))
                guards = np.column_stack(staged)
        prob = softmax(lp,axis=1)
        return np.column_stack((guards[:,0],now[:,1:],guards[:,1:])),np.column_stack((z,prob,h[4]))

    def verify_one(self,feature,candidate,arm=PRIMARY):
        if not 0<=candidate<len(self.x):
            raise ValueError('Unregistered identity')
        score,ev = self.scores(feature[None])
        margin = float(score[0,ARMS.index(arm)])
        z,prob,h = np.split(ev[0],3)
        return dict(candidate=int(candidate),margin=margin,accepted=margin>=0,version=VERSION,
                    candidate_z=float(z[candidate]),effective_neighbors=float(1/(prob@prob)),
                    nearby=int((abs(z)<=2).sum()),evidence=h.tolist())

    def save(self,path):
        with Path(path).open('xb') as f:
            np.savez(f,version=VERSION,support=self.x,cuts=self.cuts,counts=self.counts,**self.params)

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            if str(f['version'])!=VERSION or f['counts'][-1]!=len(f['support']):
                raise ValueError('Wrong drift snapshot')
            return cls(f['support'],f['counts'].tolist(),f['cuts'],
                       {k:f[k] for k in f.files if k not in {'support','counts','version','cuts'}})

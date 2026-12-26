"""Conditional fusion with receiver-held score pairs and packet-local quality information."""
import numpy as np
from scipy.special import expit, log_expit

from . import fusion
from .response import Response, episodes, optimize_pair
from .preamble import align

VERSION = 'osr-quality-1'
ARMS = ('mean','joint','fixed','packet','pair','fixed_update','packet_update','pair_update')
PRIMARY = ARMS[-1]
Q = 6


def quality(raw,restored):
    features = []
    offsets = []
    for iq in (raw,restored):
        z,theta = align(iq)
        t = z[:,20:180].reshape(-1,8,20)
        template = t.mean(1,keepdims=True)
        error = np.mean(abs(t-template)**2,axis=(1,2))
        phase = np.angle((t*template.conj()).sum(2))
        features.extend([np.log(1e-7+error),np.log(1e-7+phase.var(1))])
        offsets.append(theta)
    a,b = [v[:,0].astype(np.float64)+1j*v[:,1] for v in (raw,restored)]
    coherence = abs((a*b.conj()).sum(1))**2/((abs(a)**2).sum(1)*(abs(b)**2).sum(1))
    features.append(np.log(1e-7+np.maximum(0.,1.-coherence)))
    features.append(np.log(1e-6+abs(np.angle(np.exp(1j*(offsets[0]-offsets[1]))))))
    return np.column_stack(features)


def extract(raw,restored,encoder):
    x = fusion.extract(raw,restored,encoder)
    x[:,-1,2:2+Q] = quality(raw,restored)
    return x


def covariates(q,x):
    a = q[:,-1,2:2+Q].astype(np.float64)
    b = x[:,:,-1,2:2+Q].mean(1,dtype=np.float64)
    n,c = len(q),len(x)
    return np.concatenate((np.broadcast_to(a[:,None],(n,c,Q)),np.broadcast_to(b,(n,c,Q)),
                           abs(a[:,None]-b)),axis=-1)


def measurements(q,x):
    return fusion.measurements(q,x)[0],covariates(q,x)


def fit_weights(raw,dura,z,true):
    n,c = true.shape
    w = np.where(true,.5,.5/(c-1))/n
    weights,report = [],{}
    # Weighted regression of residual y-p_raw on (p_dura-p_raw) multiplied by quality.
    p = expit(raw)
    diff = expit(dura)-p
    for name,k in [('fixed',0),('packet',Q),('pair',3*Q)]:
        x = z[:,:,:k]
        mu,sd = x.mean((0,1)),np.maximum(1e-6,x.std((0,1)))
        design = np.concatenate((np.ones((n,c,1)),(x-mu)/sd),axis=2)
        a = (design*diff[:,:,None]).reshape(-1,k+1)
        penalty = np.diag(np.r_[1e-9,np.full(k,1e-3)])
        beta = np.linalg.solve((a.T*w.ravel())@a+penalty,
                               a.T@(w*(true-p)).ravel()+np.r_[.5e-9,np.zeros(k)])
        t = np.zeros(3*Q+1)
        t[:k] = beta[1:]/sd
        t[-1] = beta[0]-t[:k]@mu
        alpha = np.clip(z@t[:-1]+t[-1],0.,1.)
        report[name] = dict(variables=k+1,weighted_brier=float(np.sum(w*(true-p-alpha*diff)**2)),
                            mean_dura=float(np.sum(w*alpha)),clipped=float(np.sum(w*((alpha==0)|(alpha==1)))))
        weights.append(t)
    return np.stack(weights),report


def source_fit(x,rx,day,y,table):
    z,target,context = episodes(x,rx,day,y,measure=measurements)
    # episodes iterates the four sorted RX blocks, each with 3 days x 2 kits x 288 probes.
    group = np.repeat(np.unique(rx),3*2*288)
    if group.size!=len(z):
        raise ValueError('Unexpected receiver fold sizes')
    true = target[:,None]==np.arange(6)
    original,restored = np.empty_like(true,dtype=float),np.empty_like(true,dtype=float)
    summary = {}
    for r in np.unique(group):
        train = group!=r
        w = np.where(true[train],.5,.1)/train.sum()
        for tag,ix,out in [('raw',np.arange(51),original),('dura',np.arange(51,102),restored)]:
            coeff,diag = optimize_pair(z[train],ix,true[train],w)
            out[~train] = z[~train]@coeff[:-1]+coeff[-1]
            summary[f'held{r}_{tag}'] = diag
    gate,cal = fit_weights(original,restored,context,true)
    return dict(table=table,gate=gate),dict(crossfit=summary,gates=cal)


def logits(q,x,params):
    heads,_ = fusion.logits(q,x,params)
    design = covariates(q,x)
    gate = params['gate']
    alpha = np.clip(design@gate[:,:-1].T+gate[:,-1],0.,1.)
    # Endpoints contribute log(0)=-inf. Evaluate the complementary mixture
    # separately, avoiding saturation of 1-sigmoid(h) for large positive h.
    with np.errstate(divide='ignore'):
        wr,wd = np.log1p(-alpha),np.log(alpha)
    def log_mix(sign):
        return np.logaddexp(wr+log_expit(sign*heads[0])[:,:,None],
                            wd+log_expit(sign*heads[2])[:,:,None])
    h = np.moveaxis(log_mix(1)-log_mix(-1),-1,0)
    return np.stack((heads[1],heads[3],*h)),alpha[:,:,2]


class Quality(Response):
    version,arms,depth,width = VERSION,ARMS,43,142
    required = ('table','gate')
    predict = staticmethod(logits)

    def verify_one(self,feature,candidate,arm=None):
        row = super().verify_one(feature,candidate,arm)
        z = covariates(feature[None],self.x)[0,candidate]
        w = self.params['gate'][2]
        row['pair_dura_weight'] = float(np.clip(z@w[:-1]+w[-1],0,1))
        return row

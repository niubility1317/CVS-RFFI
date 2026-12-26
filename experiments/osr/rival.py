"""Frequency-conditioned impostor sampling, with explicit correction to the uniform prior."""
import numpy as np

from .expansion import cycle
from .gallery import views
from .preamble import align
from .response import episodes,logits,optimize_pair,Response

VERSION = 'osr-rival-1'
ARMS = ('ordinary_freq','closest','joint','mined','corrected','joint_update','mined_update','corrected_update')
PRIMARY = 'corrected_update'


def extract(iq,encoder):
    _,theta = align(iq)
    x = iq[:,0].astype(np.float64)+1j*iq[:,1]
    z = x*np.exp(-1j*theta[:,None]*np.arange(256)/20)
    aligned = np.stack((z.real,z.imag),axis=1).astype(np.float32)
    meta = np.zeros((len(iq),1,320))
    meta[:,0,0] = theta
    return np.concatenate((views(*encoder(iq)),cycle(iq),views(*encoder(aligned)),meta),axis=1).astype(np.float32)


def tilt(gap,law):
    scale,normalizer = law
    return .5+.5*np.exp(-gap/scale)/normalizer


def weights(gaps,true):
    n,c = gaps.shape
    scale = max(float(np.median(gaps[true])),1e-6)
    normalizer = np.exp(-gaps[~true]/scale).mean()
    if normalizer<=0:
        raise ValueError('No overlapping negative frequencies')
    law = np.array([scale,normalizer])
    # Select the closest wrong class, with equal mass for ties.
    wrong = np.where(true,np.inf,gaps)
    nearest = wrong==wrong.min(1,keepdims=True)
    closest = (true+nearest/nearest.sum(1,keepdims=True))/(2*n)
    uniform = np.where(true,.5,.5/(c-1))/n
    mined = uniform*np.where(true,1.,tilt(gaps,law))
    return law,uniform,closest,mined


def fit_linear(z,y,gaps):
    n,c,d = z.shape
    true = y[:,None]==np.arange(c)
    law,uniform,closest,mined = weights(gaps,true)
    table,diag = [],{}
    for name,weight in zip(ARMS[:4],[uniform,closest,uniform,mined],strict=True):
        ix = np.r_[:48,96:99] if name=='ordinary_freq' else np.arange(d)
        w,info = optimize_pair(z,ix,true,weight)
        table.append(w)
        negative = 2*weight[~true]
        info.update(mean_gap=float(negative@gaps[~true]),effective_pairs=float(1/(negative@negative)))
        diag[name] = info
    diag['law'] = dict(median_genuine_rad=float(law[0]),negative_normalizer=float(law[1]))
    return dict(table=np.stack([*table,table[-1]]),law=law),diag


def source_fit(x,rx,day,y):
    return fit_linear(*episodes(x,rx,day,y))


def predict(q,x,params):
    scores,gap = logits(q,x,params)
    # r_mined=log p_+ - log(p_- w). Add log w, with no normalization over query records.
    scores[4] += np.log(tilt(gap,params['law']))
    return scores,gap


class Rival(Response):
    version,arms,depth,width = VERSION,ARMS,38,100
    predict = staticmethod(predict)
    required = ('table','law')

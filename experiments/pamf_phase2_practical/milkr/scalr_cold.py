"""C0: labeled arrivals only. Six source identities remain frozen and have no target anchors."""
from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from .scalr_shared import coordinates, domain, project
from .scalr_transfer import physical_folds, signal_preserving

MODES = ('identity','joint','contrast')


def geometry(x,y,mode):
    if mode == 'contrast':
        return signal_preserving(x,y)
    if mode not in MODES:
        raise ValueError('Unknown cold-start metric')
    return domain(x,y,mode)[0]


def evidence(z,y,q):
    """Per-class evidence; all features remain local to a single observation."""
    c = int(y.max())+1
    k = len(y)//c
    binary = np.eye(c)[y]
    mu = binary.T@z/k
    dot = q@mu.T
    square = (mu*mu).sum(1)
    noise = (1-square)/(k-1)
    similarity = q@z.T
    best = np.column_stack([similarity[:,y==j].max(1) for j in range(c)])
    density = np.log(np.exp(6*similarity)@binary/k)
    return np.stack([dot,2*dot-square+noise,best,density],axis=2)


def calibrate(features,y):
    # A matched pair and an equally weighted all-impostor set estimate a likelihood ratio.
    same = np.eye(features.shape[1])[y]
    mass = np.where(same,1.,1/(features.shape[1]-1))/(2*len(y))
    mean = (features*mass[:,:,None]).sum((0,1))
    sd = np.sqrt((((features-mean)**2)*mass[:,:,None]).sum((0,1))).clip(min=1e-8)
    v = (features-mean)/sd
    def loss(w):
        raw = v@w[:-1]+w[-1]
        d = mass*(expit(raw)-same)
        value = (mass*(np.logaddexp(0,raw)-same*raw)).sum()+.01*(w[:-1]@w[:-1])
        grad = np.r_[np.einsum('ij,ijd->d',d,v)+.02*w[:-1],d.sum()]
        return value,grad
    result = minimize(loss,np.zeros(5),jac=True,bounds=[(0,None)]*4+[(None,None)],method='L-BFGS-B')
    if not result.success:
        raise ArithmeticError(result.message)
    w = result.x[:-1]/sd
    return w, float(result.x[-1]-mean@w)


@dataclass
class Cold:
    names: tuple
    ids: tuple
    x: np.ndarray
    y: np.ndarray
    mode: str
    path: str
    version: str
    transform: np.ndarray
    coef: np.ndarray
    bias: float

    @classmethod
    def append(cls,names,x,labels,ids,mode,path,version,prev=None):
        names = tuple(names)
        ids = tuple(map(str,ids))
        start = len(prev.names) if prev else 6
        if (len(names)<=start or len(set(names))!=len(names) or len(set(ids))!=len(ids)
            or x.shape!=(len(ids),8,64) or len(ids)!=5*(len(names)-start)
            or not np.array_equal(labels,np.repeat(np.arange(start,len(names)),5))):
            raise ValueError('C0 accepts only five distinct observations per newly registered identity')
        if prev and (names[:start]!=prev.names or prev.path!=path or mode!=prev.mode
                     or prev.version==version or set(prev.ids).intersection(ids)):
            raise ValueError('Cold registration prefix mismatch')
        y = np.asarray(labels,dtype=np.int64)-6
        if prev:
            x = np.concatenate((prev.x,x))
            y = np.concatenate((prev.y,y))
            ids = prev.ids + ids
        val = np.empty((len(y),len(names)-6,4))
        for tr,te in physical_folds(y,ids):
            w = geometry(x[tr],y[tr],mode)
            val[te] = evidence(project(x[tr],w),y[tr],project(x[te],w))
        coef,bias = calibrate(val,y)
        return cls(names,ids,x,y,mode,path,version,geometry(x,y,mode),coef,bias)

    def predict(self,x,p):
        if p.shape!=(len(x),6) or not np.isfinite(p).all() or (p<0).any() or not np.allclose(p.sum(1),1):
            raise ValueError('Frozen six-class posterior required')
        z,q = project(self.x,self.transform),project(x,self.transform)
        e = evidence(z,self.y,q)
        raw = e@self.coef+self.bias
        old = np.log(p.clip(min=1e-12))
        scores = np.column_stack((old,raw-np.log(raw.shape[1])))
        return scores,raw,np.maximum(2-2*e[:,:,2],0.)

    def save(self,path):
        with open(path,'xb') as f:
            np.savez_compressed(f,**vars(self))

    @classmethod
    def load(cls,path):
        with np.load(path,allow_pickle=False) as f:
            args = dict(f)
        for key in ('names','ids'):
            args[key] = tuple(args[key].tolist())
        for key in ('mode','path','version','bias'):
            args[key] = args[key].item()
        return cls(**args)

    def predict_one(self,mapped):
        if len(mapped['teacher_probs'])!=1:
            raise ValueError('Expected one observation')
        scores,raw,local = self.predict(coordinates(mapped),mapped['teacher_probs'])
        top = np.partition(scores[0],-2)[-2:]
        return dict(classes=self.names,coordinate_version=self.version,mode=self.mode,path=self.path,
                    raw_scores=np.r_[scores[0,:6],raw[0]],scores=scores[0],
                    new_local_distances=local[0],old_local_distances=None,
                    group_gap=float(scores[0,:6].max()-scores[0,6:].max()),margin=float(top[1]-top[0]))

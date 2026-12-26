"""R19: regularize residual whitening along identity contrasts; learn scores out of fold."""
from dataclasses import dataclass

import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax, logsumexp
from scipy.linalg import cho_solve

from .scalr_shared import OLD, domain, project, kernel, _support, coordinates
from .support_ridge_prior import fit as reliability
from .scalr_incremental import _prior

FOLD_MODES = ('protect_old0', 'protect_joint0', 'protect_old1', 'protect_joint1')
VARIANTS = ('fixed_space', 'residual_space', 'contrast', 'continual', *FOLD_MODES)


def signal_preserving(x, y, mode='joint'):
    """Use no identity outside the residual-estimation set, including held-out folds."""
    white, df, rho = domain(x, y, mode)
    if not df:
        return white
    labels = np.unique(y)
    if mode.startswith('old'):
        labels = labels[labels<OLD]
    if mode[-1].isdigit():
        labels = labels[(labels>=OLD) | (labels%2 != int(mode[-1]))]
    means = np.stack([x[y==j].mean(0) for j in labels])
    diff = means-means.mean(0)
    between = np.einsum('nvi,nvj->vij',diff,diff)/(len(labels)-1)
    noise = sum(((x[y==j]-mu)**2).sum((0,2)) for j,mu in zip(labels,means)) / (df*x.shape[2])
    k = int((y==labels[0]).sum())
    eig, vec = np.linalg.eigh(between)
    # Directions with between-class energy above the sampling-noise floor are protected.
    scale = np.minimum(1., np.sqrt(noise[:,None]/(k*np.maximum(eig,1e-14))))
    q = (vec * scale[:,None,:]) @ vec.transpose(0,2,1)
    eye = np.eye(x.shape[2])
    return eye + q @ (white-eye) @ q


def physical_folds(y, ids):
    counts = np.bincount(y)
    if counts.min() != counts.max() or counts.min() < 2 or len(set(ids)) != len(y):
        raise ValueError('Distinct balanced multi-shot support required')
    rows = np.stack([sorted(np.flatnonzero(y==i),key=lambda j:ids[j]) for i in range(len(counts))])
    for test in rows.T:
        take = np.ones(len(y),bool)
        take[test] = False
        yield np.flatnonzero(take), test


@dataclass
class Bank:
    z: np.ndarray
    transform: np.ndarray
    y: np.ndarray
    p: np.ndarray
    coefficients: np.ndarray
    intercepts: np.ndarray

    @classmethod
    def fit(cls, x, p, y, mode):
        if mode.startswith('protect_'):
            w = signal_preserving(x,y,mode.split('_')[1])
        else:
            w = signal_preserving(x,y) if mode=='contrast' else domain(x,y,mode)[0]
        z = project(x,w)
        c = int(y.max())+1
        sim = z @ z.T
        prior = _prior(p, reliability(p,y), c)
        target = np.eye(c)[y]
        rhs = np.column_stack((target,target-prior,np.ones(len(y))))
        alphas, biases = [], []
        for gram, lam in ((kernel(sim),.001),(kernel(sim),.1),(np.exp(2*(sim-1)),.1)):
            factor = np.linalg.cholesky(gram+lam*np.eye(len(y)))
            solution = cho_solve((factor,True),rhs)
            intercept = solution[:,:-1].sum(0)/solution[:,-1].sum()
            alphas.append(solution[:,:-1]-solution[:, -1:]*intercept)
            biases.append(intercept)
        return cls(z,w,y,p,np.stack(alphas),np.stack(biases))

    def logits(self, x, p):
        z = project(x, self.transform)
        sim = z @ self.z.T
        c = int(self.y.max())+1
        prior = _prior(p,reliability(self.p,self.y),c)
        vectors = []
        for g, a, b in zip((kernel(sim),kernel(sim),np.exp(2*(sim-1))),
                            self.coefficients,self.intercepts):
            raw, residual = np.split(g @ a+b,2,axis=1)
            vectors.extend((raw,residual+prior))
        members = np.eye(c)[self.y]
        means = (members.T @ self.z) / members.sum(0)[:,None]
        # Predictive location and local support density supply non-ridge evidence.
        k = len(self.y)//c
        radius = (1-(means**2).sum(1))/(k-1)
        vectors.append(2*z@means.T-(means**2).sum(1)+radius)
        vectors.append(np.log(np.exp(6*sim) @ members))
        stack = np.stack(vectors,axis=-1)
        return stack-stack.mean(1,keepdims=True), np.maximum(2-2*sim,0)


def calibrate(a, y, cut, previous=None):
    # Class-balanced posterior loss. Equal total old/new mass, no query priors.
    c = a.shape[1]
    mass = np.full(len(y), 1/len(y))
    correct = np.zeros(len(y),bool)
    if c>OLD:
        mass = np.where(y<OLD, .5/(y<OLD).sum(), .5/(y>=OLD).sum())
    if previous is not None:
        if previous.shape!=(int((y<cut).sum()),cut):
            raise ValueError('Wrong historical coverage')
        correct[y<cut] = previous.argmax(1)==y[y<cut]
    scale = np.sqrt((a*a).mean((0,1))).clip(min=1e-7)
    a = a/scale
    design = np.zeros((*a.shape[:2],a.shape[2]+2))
    design[:,:,:-2] = a
    if c>OLD:
        design[:,:OLD,-2] = 1.
    if previous is not None:
        design[:,:cut,-1] = 1.
    targets = np.eye(c)[y]
    base = np.zeros(design.shape[2])
    base[:-2] = 2./a.shape[2]
    weight = mass.copy()
    if previous is not None:
        # Put a second loss on the vulnerable subset and an equal mass on the arriving batch.
        for group, mass_share in ((correct & (y<OLD),.25), (correct & (y>=OLD),.25), (y>=cut,.5)):
            if group.any():
                weight[group] += mass_share/group.sum()
        weight /= weight.sum()
    def objective(w):
        values = design@w
        delta = w-base
        grad = np.einsum('n,nc,ncd->d',weight,softmax(values,axis=1)-targets,design)
        loss = weight@(logsumexp(values,axis=1)-(values*targets).sum(1))
        return loss+.05*(delta@delta), grad+.1*delta
    fit = minimize(objective,base,jac=True,bounds=[(0,None)]*len(scale)+[(None,None),(0,None)],
                   method='L-BFGS-B')
    if not fit.success:
        raise ArithmeticError(fit.message)
    coef = fit.x.copy()
    coef[:-2] /= scale
    return coef


def compose(values, coeff, cut, previous=None):
    out = values @ coeff[:-2]
    out[:, :OLD] += coeff[-2]
    if previous is not None:
        now = out[:, :cut]
        # Pool only historical contrasts. The calibrated prior controls cross-cohort competition.
        pooled = (now+previous)*.5
        out[:, :cut] = pooled-pooled.max(1,keepdims=True)+now.max(1,keepdims=True)
    out[:, :cut] += coeff[-1]
    return out


@dataclass
class Transfer:
    names: tuple
    ids: tuple
    x: np.ndarray
    p: np.ndarray
    y: np.ndarray
    path: str
    version: str
    banks: dict
    coefficients: dict
    held: np.ndarray
    cut: int

    @classmethod
    def register(cls, names, x, p, y, ids, path, version, prev=None):
        names = tuple(names)
        cut = len(prev.names) if prev else 0
        if len(set(names))!=len(names) or (not prev and len(names)!=6) or len(names)<=cut:
            raise ValueError('Invalid registration order')
        if prev and (names[:cut]!=prev.names or path!=prev.path or prev.version==version
                     or set(map(str,ids)).intersection(prev.ids)):
            raise ValueError('Invalid state prefix or physical IDs')
        if x.shape!=(len(y),8,64) or len(y)!=5*(len(names)-cut):
            raise ValueError('R19 is fixed at K5')
        y,ids = _support({'x':x,'teacher_probs':p},y,ids,cut,5)
        if prev:
            x,p,y = (np.concatenate((a,b)) for a,b in ((prev.x,x),(prev.p,p),(prev.y,y)))
            ids = prev.ids + ids
        banks, coefficients = {}, {}
        for mode in ('identity','joint','contrast'):
            val = np.empty((len(y),len(names),8))
            for tr, te in physical_folds(y, ids):
                val[te] = Bank.fit(x[tr],p[tr],y[tr],mode).logits(x[te],p[te])[0]
            banks[mode] = Bank.fit(x,p,y,mode)
            coefficients[mode] = calibrate(val,y,cut)
        for mode in FOLD_MODES:
            banks[mode] = Bank.fit(x,p,y,mode)
            coefficients[mode] = coefficients['identity']
        prior = prev.held if prev else None
        coefficients['continual'] = calibrate(val,y,cut,prior)
        held = compose(val,coefficients['continual'],cut)
        if prev:
            # Historical predictions are defined only on previous physical records.
            held[:len(prior)] = compose(val[:len(prior)],coefficients['continual'],cut,prior)
        return cls(names,ids,x,p,y,path,version,banks,coefficients,held,cut)

    def save(self, file):
        payload = {k:v for k,v in vars(self).items() if k not in ('banks','coefficients')}
        for mode, coef in self.coefficients.items():
            payload[mode+'_coef'] = coef
        for mode, bank in self.banks.items():
            for name in ('z','transform','coefficients','intercepts'):
                payload[mode+'_'+name] = getattr(bank,name)
        with open(file,'xb') as out:
            np.savez_compressed(out, **payload)

    @classmethod
    def load(cls, file):
        with np.load(file,allow_pickle=False) as raw:
            a = dict(raw)
        banks = {m:Bank(a[m+'_z'],a[m+'_transform'],a['y'],a['p'],a[m+'_coefficients'],
                        a[m+'_intercepts']) for m in ('identity','joint','contrast',*FOLD_MODES)}
        scales = {m:a[m+'_coef'] for m in (*banks,'continual')}
        return cls(tuple(a['names'].tolist()),tuple(a['ids'].tolist()),a['x'],a['p'],a['y'],
                   a['path'].item(),a['version'].item(),banks,scales,a['held'],a['cut'].item())


def infer(chain,x,p):
    prev = None
    for i,head in enumerate(chain):
        if head.cut!=(len(prev.names) if prev else 0) or (prev and
                (prev.path!=head.path or head.names[:head.cut]!=prev.names or
                 head.ids[:len(prev.ids)]!=prev.ids)):
            raise ValueError('Invalid chain')
        raw, distances = head.banks['contrast'].logits(x,p)
        scores = compose(raw, head.coefficients['continual'],head.cut, prior if prev else None)
        prior, prev = scores, head
    out = {'continual':scores,'contrast':compose(raw,head.coefficients['contrast'],head.cut)}
    for name, key in [('identity','fixed_space'),('joint','residual_space')]:
        values, _ = head.banks[name].logits(x,p)
        out[key] = compose(values,head.coefficients[name],head.cut)
    for mode in FOLD_MODES:
        values, _ = head.banks[mode].logits(x,p)
        out[mode] = compose(values,head.coefficients[mode],head.cut)
    return out, distances, raw


def predict_one(chain,mapped):
    x,p = coordinates(mapped), mapped['teacher_probs']
    if len(x)!=1 or len(p)!=1:
        raise ValueError('One observation required')
    out, distances, raw = infer(chain,x,p)
    head, score = chain[-1], out['continual'][0]
    top = np.partition(score,-2)[-2:]
    return dict(classes=head.names, coordinate_version=head.version, path=head.path,
                scores=score, raw_scores=raw[0]@head.coefficients['continual'][:-2],
                local_distances=np.array([distances[0,head.y==i].min() for i in range(len(score))]),
                group_gap=float(score[:6].max()-score[6:].max()) if len(score)>6 else None,
                margin=float(top[1]-top[0]))

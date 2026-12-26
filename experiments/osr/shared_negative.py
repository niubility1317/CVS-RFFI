"""Equal-budget source gallery verification with receiver-held joint false-accept mining."""
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit,logsumexp,softmax

from .fusion import extract,measurements,logits
from .response import Response,optimize_pair
from .expansion import mixture

VERSION = 'osr-shared-negative-1'
ARMS = ('joint','known','known_hard','exposed','exposed_hard','known_hard_update',
        'exposed_update','hard_update')
PRIMARY = 'hard_update'


def triples(x,aux,rx,day,y):
    if (len(x)!=1728 or aux.shape!=x.shape or set(rx)!={1,3,4,6}
            or set(day)!={1,2,3} or set(y)!=set(range(6))):
        raise ValueError('Wrong source or reserved receiver')
    z,o,labels,receivers,expose = [],[],[],[],[]
    for r in np.unique(rx):
        for d in np.unique(day):
            ref = np.stack([np.flatnonzero((rx==r)&(day==d)&(y==j)) for j in range(6)])
            q = np.flatnonzero((rx==r)&(day!=d))
            if ref.shape!=(6,24) or len(q)!=288:
                raise ValueError('Wrong source episode size')
            for kit,start in enumerate((0,5)):
                bank = x[ref[:,start:start+5]]
                z.append(measurements(x[q],bank)[0])
                o.append(measurements(aux[q],bank)[0])
                labels.append(y[q])
                receivers.append(rx[q])
                # Every probe has exactly one auxiliary-negative kit per support day.
                expose.append((np.arange(len(q))+kit)%2==0)
    return tuple(np.concatenate(a) for a in (z,o,labels,receivers,expose))


def exclude(z,omit):
    n,c,d = z.shape
    return z[omit[:,None]!=np.arange(c)].reshape(n,c-1,d)


def difficulty(z,neg,aux,y,groups):
    """The mining heads for receiver r never see its observations at fit time."""
    true = np.arange(6)==y[:,None]
    values = np.zeros((2,len(z),2))
    folds = {}
    for r in np.unique(groups):
        train = groups!=r
        weights = np.where(true[train],.5,.1)/train.sum()
        for j,ix in enumerate([np.arange(51),np.arange(51,102)]):
            w,diag = optimize_pair(z[train],ix,true[train],weights)
            folds[f'held{r}_{j}'] = diag
            for k,x in enumerate([neg,aux]):
                values[k,~train,j] = mixture(x[~train]@w[:-1]+w[-1])
    return values.min(2),folds


def hard_weights(score):
    # Within each RX / reference day / kit, assign equal total mass to each task.
    # Half uniform, half concentrated on the top quartile (ties share boundary mass).
    a = score.reshape(-1,288)
    cut = np.partition(a,216,axis=1)[:,216,None]
    superior,equal = a>cut,a==cut
    share = (72-superior.sum(1))/equal.sum(1)
    top = superior+equal*share[:,None]
    return (.5+2.*top).reshape(-1)


def loss(theta,pos,neg,target,weight):
    n,c = pos.shape[:2]
    p = pos@theta[:-1]+theta[-1]
    m = neg@theta[:-1]+theta[-1]
    i = np.arange(n)
    norm = logsumexp(p,axis=1)
    sp,sn = norm-np.log(c),logsumexp(m,axis=1)-np.log(c)
    value = .5*np.mean(np.logaddexp(0.,-sp)+weight*np.logaddexp(0.,sn))
    value += .2*np.mean(norm-p[i,target])+.005*(theta[:-1]@theta[:-1])
    gp = softmax(p,axis=1)*(.5*(expit(sp)-1)+.2)[:,None]
    gp[i,target] -= .2
    gm = .5*softmax(m,axis=1)*(weight*expit(sn))[:,None]
    grad = (np.einsum('nc,ncd->d',gp,pos)+np.einsum('nc,ncd->d',gm,neg))/n
    return value,np.r_[grad+.01*theta[:-1],(gp.sum()+gm.sum())/n]


def source_fit(x,rx,day,y,table,auxiliary):
    z,o,y,groups,expose = triples(x,auxiliary,rx,day,y)
    # Positive: remove a rotating incorrect identity. Negative: remove only the true one.
    omit = (y+1+np.arange(len(y))%5)%6
    true_column = y-(omit<y).astype(int)
    pos,neg,aux = exclude(z,omit),exclude(z,y),exclude(o,y)
    selection,folds = difficulty(z,neg,aux,y,groups)
    mu = z.mean((0,1))
    sd = np.maximum(z.std((0,1)),1e-5)
    pos = (pos-mu)/sd
    result = np.empty_like(table)
    result[0] = table[3]
    scores = {}
    for enabled in [False,True]:
        indicator = expose if enabled else np.zeros(len(expose),bool)
        samples = (np.where(indicator[:,None,None],aux,neg)-mu)/sd
        rank = np.where(indicator,selection[1],selection[0])
        for hard in [False,True]:
            j = 1+2*int(enabled)+int(hard)
            w = hard_weights(rank) if hard else np.ones(len(rank))
            opt = minimize(loss,np.zeros(z.shape[-1]+1),args=(pos,samples,true_column,w),
                           method='L-BFGS-B',jac=True)
            if not opt.success:
                raise RuntimeError(opt.message)
            beta = opt.x[:-1]/sd
            result[j] = np.r_[beta,opt.x[-1]-beta@mu]
            scores[ARMS[j]] = dict(iterations=opt.nit,start=float(np.log(2)+.2*np.log(5)),end=float(opt.fun),
                auxiliary_probes=int(indicator.sum()),auxiliary_mass=float(w[indicator].sum()/w.sum()),
                effective_probes=float(w.sum()**2/(w@w)),mining_score=float(np.average(rank,weights=w)))
    return dict(table=result),dict(miners=folds,models=scores)


class SharedNegative(Response):
    version,arms,depth,width = VERSION,ARMS,43,142
    predict = staticmethod(logits)

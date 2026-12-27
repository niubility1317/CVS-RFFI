"""Complementary PA evidence for each enrolled identity before marginalization."""
import numpy as np
from scipy.special import logsumexp

from . import branch_correlation as branch, template_exposure
from .branch_correlation import SPACE, DEPTH, encode, extract
from .witness_persistence import cached_replay

VERSION='osr-identity-mixture-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'marginal_top','marginal_mix','residual_top','residual_mix')
PRIMARY='residual_mix'


def calibration(pairs):
    """Two equal-prior Gaussian increments, one conditional on the original match."""
    n=pairs.shape[1]
    same=np.broadcast_to(np.eye(n,dtype=bool),pairs.shape[:-1])
    groups=[pairs[same],pairs[~same]]
    mu=np.stack([v.mean(0) for v in groups])
    h,w=mu.T
    centered=[v-avg for v,avg in zip(groups,mu)]
    pooled=sum(d.T@d/len(d) for d in centered)/2
    beta=pooled[0,1]/pooled[0,0] if pooled[0,0]>1e-12 else 0.
    rows=[]
    for b in (0.,beta):
        residual=w-b*h
        var=sum(np.square(d[:,1]-b*d[:,0]).mean() for d in centered)/2
        scale=(residual[0]-residual[1])/var if var>1e-12 else 0.
        rows.append([b,*residual,var,scale])
    result=np.array(rows)
    if not np.isfinite(result).all():
        raise ValueError('Unusable held-pair calibration')
    return result


def observations(x,table):
    pairs=[]
    n=len(x)
    for f in range(5):
        bank=np.delete(x,f,axis=1)
        core=bank[:,:,:branch.spectral.DEPTH].copy()
        probes=x[:,f,:branch.spectral.DEPTH].copy()
        panel=branch.w.Comparison(core,table)(probes)[1]
        offsets=np.stack([template_exposure.shifts(panel[None],i)[1] for i in range(n)])
        centers=branch.unfold(bank).mean(1,dtype=float)
        witness=branch.similarities(branch.unfold(x[:,f]).astype(float),centers)
        pairs.append(np.stack((panel+offsets,witness[:,1]),axis=-1))
    return np.stack(pairs)


def increments(h,similarity,rule):
    """The winning-only control selects before incorporating the new evidence."""
    top=h.argmax(1)
    ix=np.arange(len(h))
    before=logsumexp(h,axis=1)
    out=[]
    for beta,known,other,_,scale in rule:
        llr=(similarity-beta*h-.5*(known+other))*scale
        out.extend((llr[ix,top],logsumexp(h+llr,axis=1)-before))
    return np.column_stack(out)


class Mixture(branch.Correlation):
    version=VERSION
    compute=staticmethod(increments)

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        state.params[f'mix_{n}']=calibration(observations(state.x,state.params['table']))
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                key=f'mix_{n}'
                rule=data[key]
                if rule.shape!=(2,5) or not np.isfinite(rule).all():
                    raise ValueError('Invalid complementary likelihood state')
                state.params[key]=rule
        return state

    def replay(self,quartet,stages):
        scores,evidence,witness=super().replay(quartet,stages)
        n=len(self.x)
        columns=scores[:,[0,1,2,6]]
        h=evidence[:,n:2*n]
        delta=self.compute(h,witness[:,1],self.params[f'mix_{n}'])
        return np.column_stack((columns,columns[:,3:4]+delta)),evidence,witness


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Mixture

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]

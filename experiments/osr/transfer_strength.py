"""Estimate conditional signal strength across transmitter-disjoint pair subsets."""
import numpy as np
from scipy.special import logsumexp

from . import branch_correlation as branch,template_exposure
from .branch_correlation import SPACE,DEPTH,encode,extract
from .witness_persistence import cached_replay

VERSION='osr-transfer-strength-1'
ARMS=('quartet','peak_event','weighted','pa_event',
      'pa_transfer','joint_fit','joint_equal','joint_transfer')
PRIMARY='joint_transfer'


def observations(x,table):
    pairs=[]
    n=len(x)
    for f in range(5):
        bank=np.delete(x,f,axis=1)
        model=branch.w.Comparison(bank[:,:,:branch.spectral.DEPTH].copy(),table)
        panel=model(x[:,f,:branch.spectral.DEPTH].copy())[1]
        offsets=np.stack([template_exposure.shifts(panel[None],i)[1] for i in range(n)])
        centers=branch.unfold(bank).mean(1,dtype=float)
        w=branch.similarities(branch.unfold(x[:,f]).astype(float),centers)
        pairs.append(np.concatenate(((panel+offsets)[:,:,None],w.transpose(0,2,1)),axis=2))
    return np.stack(pairs)


def directions(pairs):
    """Shared within-relation covariance, with the current h regressed out."""
    same=np.broadcast_to(np.eye(pairs.shape[1],dtype=bool),pairs.shape[:-1])
    groups=pairs[same],pairs[~same]
    mu=np.stack([g.mean(0) for g in groups])
    cov=sum((g-m).T@(g-m)/len(g) for g,m in zip(groups,mu))/2
    beta=cov[0,1:]/cov[0,0] if cov[0,0]>1e-12 else np.zeros(3)
    remove=np.column_stack((-beta,np.eye(3)))
    residual=remove@cov@remove.T
    contrast=mu[0]-mu[1]
    delta=remove@contrast
    pa=np.zeros(3)
    if residual[1,1]>1e-12:
        pa[1]=delta[1]/residual[1,1]
    eig,axes=np.linalg.eigh(residual)
    inv=np.divide(1.,eig,out=np.zeros_like(eig),where=eig>1e-12)
    multi=axes@(inv*(axes.T@delta))
    slopes=np.stack((pa,multi))@remove
    return np.column_stack((slopes,-slopes@mu.mean(0))),np.maximum(slopes@contrast,0.)


def calibration(pairs):
    """Condition on a fixed score table. Delete row and column i before fitting a direction."""
    if pairs.ndim!=4 or pairs.shape[1]!=pairs.shape[2] or pairs.shape[-1]!=4 or not np.isfinite(pairs).all():
        raise ValueError('Malformed enrollment pair table')
    weights,fit=directions(pairs)
    n=pairs.shape[1]
    held=np.empty((n,2))
    for i in range(n):
        visible=np.arange(n)!=i
        train=pairs[:,visible][:,:,visible]
        folds,_=directions(train)
        difference=pairs[:,i,i].mean(0)-pairs[:,i,visible].mean((0,1))
        held[i]=folds[:,:4]@difference
    transfer=np.clip(held.mean(0),0.,fit)
    numerator=np.array([transfer[0],fit[1],fit[0],transfer[1]])
    denominator=fit[[0,1,1,1]]
    factor=np.sqrt(np.divide(numerator,denominator,out=np.zeros(4),where=denominator>1e-12))
    rule=weights[[0,1,1,1]]*factor[:,None]
    return rule,np.stack((fit,held.mean(0),transfer)),held


def increments(h,witness,rule):
    features=np.concatenate((h[:,:,None],witness.transpose(0,2,1)),axis=2)
    llr=features@rule[:,:4].T+rule[:,4]
    return logsumexp(h[:,:,None]+llr,axis=1)-logsumexp(h,axis=1,keepdims=True)


class Transfer(branch.Correlation):
    version=VERSION

    @classmethod
    def register(cls,batch,previous=None,params=None):
        state=super().register(batch,previous,params)
        n=len(state.x)
        rule,summary,held=calibration(observations(state.x,state.params['table']))
        state.params.update({f'coef_{n}':rule,f'strength_{n}':summary,f'folds_{n}':held})
        return state

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as data:
            for n in state.counts:
                for label,shape in [('coef',(4,5)),('strength',(3,2)),('folds',(n,2))]:
                    key=f'{label}_{n}'
                    v=data[key]
                    if v.shape!=shape or not np.isfinite(v).all():
                        raise ValueError('Invalid stored transfer statistics')
                    state.params[key]=v
        return state

    def replay(self,quartet,stages):
        scores,evidence,witness=super().replay(quartet,stages)
        n=len(self.x)
        columns=scores[:,[0,1,2,6]]
        delta=increments(evidence[:,n:2*n],witness,self.params[f'coef_{n}'])
        return np.column_stack((columns,columns[:,3:4]+delta)),evidence,witness


class Membership(branch.Membership):
    version,arms,primary,backend=VERSION,ARMS,PRIMARY,Transfer

    def identity_scores(self,h,arm):
        return h.reshape(4,-1)[ARMS.index(arm)//2]

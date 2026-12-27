"""Nested, support-calibrated likelihood for a probe's change after new enrollment."""
from functools import cached_property
import numpy as np
from . import named_views as views, named_support as prior, partial_identity as partial, band_span as band
from .six_response import DEPTH,SPACE,encode,extract

VERSION='osr-named-change-1'
ARMS=(*prior.ARMS[:5],'joint_pair','marginal_change','conditional_change')
PRIMARY='conditional_change'


def change(z,old):
    if old is None:
        return np.zeros_like(z)
    if (old.shape[:2]!=z.shape[:2] or not 0<old.shape[2]<z.shape[2] or
            not np.isfinite(old).all()):
        raise ValueError('Invalid old roster')
    # An old name has its own reference. New names share the strongest previous match.
    score=old.mean(1)
    leaders=score==score.max(1,keepdims=True)
    ref=(old*leaders[:,None]).sum(2)/leaders.sum(1,keepdims=True)
    diff=z-ref[:,:,None]
    diff[:,:,:old.shape[2]]=z[:,:,:old.shape[2]]-old
    return diff


def paired_samples(K,last,*,with_age=False):
    n=K.shape[1]//5
    ix=np.arange(n*5).reshape(n,5)
    positive,negative=[],[]
    for f in range(5):
        probes=ix[:,f]
        train=np.delete(ix,f,axis=1)
        def project(rows):
            s=rows.ravel()
            return partial.responses(band.fit(K[:,s][:,:,s],4),K[:,probes][:,:,s],K[:,probes,probes])
        intact=project(train[:last])
        for i in range(n):
            keep=np.arange(n)!=i
            # Withhold the same device and the same probe in both libraries.
            old=project(train[:last][keep[:last]]) if i<last else intact
            z=project(train[keep])
            delta=change(z,old).transpose(0,2,1)
            x=views.pairs(z)[1]
            pick=z[:,1].argmax(1)
            obs=np.concatenate((x,delta),axis=2)[np.arange(n),pick]
            if with_age:
                obs=np.column_stack((obs,pick>=old.shape[2]))
            positive.append(obs[keep])
            negative.append(obs[i])
    return np.concatenate(positive),np.stack(negative)


def fit(a,b,alpha):
    """Keep the current-view block of the covariance identical to R96."""
    p,q=a-a.mean(0),b-b.mean(0)
    S=.5*(p.T@p/len(p)+q.T@q/len(q))
    scale=max(np.trace(S[:12,:12])/12.,1.e-12)
    C=(1.-alpha)*S+alpha*scale*np.eye(18)
    mu=.5*(a.mean(0)+b.mean(0))
    dx,dy=np.split(a.mean(0)-b.mean(0),[12])
    B=np.linalg.solve(C[:12,:12],C[:12,12:]).T
    marginal=np.linalg.solve(C[12:,12:],dy)
    conditional=np.linalg.solve(C[12:,12:]-B@C[:12,12:],dy-B@dx)
    slopes=np.stack((np.r_[np.zeros(12),marginal],np.r_[-conditional@B,conditional]))
    return np.column_stack((slopes,-slopes@mu))


def rules(params,n):
    return params[f'joint_{n}'],params[f'change_{n}']


def all_claims(base,z,rule):
    if z.ndim!=3 or z.shape[1]!=12 or not np.isfinite(z).all():
        raise ValueError('Expected aligned current and change fields')
    joint,coef=rule
    x=views.pairs(z[:,:6])[1]
    old=x@joint[:12]+joint[12]
    delta=np.concatenate((x,z[:,6:].transpose(0,2,1)),axis=2)@coef[:,:18].T+coef[:,18]
    lr=np.concatenate((old[:,:,None],old[:,:,None]+delta),axis=2)
    return base[:,None,None]+np.tanh(.5*lr)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Change(views.Views):
    version=VERSION

    def fit_nomination(self):
        super().fit_nomination()
        n=len(self.x)
        item=np.zeros((2,19))
        if len(self.counts)>1:
            item=fit(*paired_samples(self.gram,self.counts[-2]),self.params[f'joint_{n}'][-1])
        self.params[f'change_{n}']=item

    @cached_property
    def previous(self):
        end=self.counts[-2]*5
        return self.bank[:end],band.fit(self.gram[:,:end,:end],5)

    def full(self,q):
        s,h,w,z=super().full(q)
        old=None
        if len(self.counts)>1:
            bank,models=self.previous
            old=partial.responses(models,*self.kernel(q,bank))
        return s,h,w,np.concatenate((z,change(z,old)),axis=1)

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            for n in state.counts:
                key=f'change_{n}'
                model=f[key]
                if model.shape!=(2,19) or not np.isfinite(model).all():
                    raise ValueError('Invalid change calibration')
                state.params[key]=model
        return state


def cached_replay(root,cfg,state,ids):
    # The R87 replay validates every prefix's split, roster, feature space, arms and IDs.
    s,h,w,z=views.cached_replay(root,cfg,state,ids)
    old=None
    if len(state.gate.counts)>1:
        n=state.gate.counts[-2]
        with np.load(root.parent/cfg['branch_ref']/'osr'/f'pred-{n}.npz',allow_pickle=False) as f:
            old=f['predictive']
    return s,h,w,np.concatenate((z,change(z,old)),axis=1)


class Membership(views.Membership):
    version,backend=VERSION,Change
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

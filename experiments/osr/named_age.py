"""Compare age-specific evidence for a nominated template, with and without nomination priors."""
import numpy as np
from . import named_change as change,named_views as views,named_support as prior
from .named_change import DEPTH,SPACE,encode,extract,cached_replay

VERSION='osr-named-age-1'
ARMS=(*prior.ARMS[:5],'joint_pair','age_density','age_prior')
PRIMARY='age_prior'


def by_age(a,b,alpha):
    """Fit within-age change distributions, keeping R97's common scale."""
    pos,neg=a[:,:18],b[:,:18]
    p,q=pos[:,:12],neg[:,:12]
    ridge=alpha*max(.5*(p.var(0)+q.var(0)).mean(),1.e-12)
    cells=np.zeros((2,10))
    for g in range(2):
        x=pos[a[:,18]==g,12:]
        y=neg[b[:,18]==g,12:]
        cells[g,8:]=len(x),len(y)
        # Positive probes recur under multiple exclusions. Give each probe unit total mass.
        cells[g,7]=np.log((len(b)*len(x)/len(a)+.5)/(len(y)+.5))
        if not len(x) or not len(y):
            # An unobserved conditional distribution contributes no density evidence.
            continue
        u,v=x-x.mean(0),y-y.mean(0)
        S=.5*(u.T@u/len(x)+v.T@v/len(y))
        w=np.linalg.solve((1.-alpha)*S+ridge*np.eye(6),x.mean(0)-y.mean(0))
        cells[g,:6]=w
        cells[g,6]=-.5*w@(x.mean(0)+y.mean(0))
    return cells


def rules(params,n):
    return params[f'joint_{n}'],params[f'age_{n}'],int(params[f'previous_{n}'])


def all_claims(base,z,rule):
    joint,age,last=rule
    if z.ndim!=3 or z.shape[1]!=12 or not np.isfinite(z).all() or not 0<=last<z.shape[2]:
        raise ValueError('Invalid cohort or paired responses')
    x=views.pairs(z[:,:6])[1]
    current=x@joint[:12]+joint[12]
    pars=age[(np.arange(z.shape[2])>=last).astype(int)]
    density=(z[:,6:].transpose(0,2,1)*pars[:,:6]).sum(2)+pars[:,6]
    llr=np.stack((current,current+density,current+density+pars[:,7]),axis=2)
    return base[:,None,None]+np.tanh(.5*llr)


def recompute(base,z,rule,pred):
    return np.column_stack((base,prior.lookup(all_claims(base,z,rule),pred)))


class Age(change.Change):
    version=VERSION

    def fit_nomination(self):
        views.Views.fit_nomination(self)
        n=len(self.x)
        last=self.counts[-2] if len(self.counts)>1 else 0
        cells=np.zeros((2,10))
        ref=np.zeros((2,19))
        if last:
            a,b=change.paired_samples(self.gram,last,with_age=True)
            alpha=self.params[f'joint_{n}'][-1]
            cells=by_age(a,b,alpha)
            ref=change.fit(a[:,:18],b[:,:18],alpha)
        self.params.update({f'change_{n}':ref,f'age_{n}':cells,f'previous_{n}':np.array(last)})

    @classmethod
    def load(cls,path):
        state=super().load(path)
        with np.load(path,allow_pickle=False) as f:
            last=0
            for n in state.counts:
                cells=f[f'age_{n}']
                previous=f[f'previous_{n}']
                if cells.shape!=(2,10) or not np.isfinite(cells).all() or previous.shape!=() or int(previous)!=last:
                    raise ValueError('Invalid registration cohort')
                state.params.update({f'age_{n}':cells,f'previous_{n}':previous})
                last=n
        return state


class Membership(change.Membership):
    version,backend=VERSION,Age
    claim_arms,claim_primary=ARMS[-3:],PRIMARY
    claim_rule=staticmethod(all_claims)
    claim_parameters=staticmethod(rules)


def bind_run(root,cfg):
    prior.bind_run(root,cfg,arms=ARMS,controls=(0,1,2,3,4),space=SPACE)


def verify_bound(folder,n,gate,pred):
    prior.verify_bound(folder,n,gate,pred,claim_rule=all_claims,assemble=recompute,parameters=rules)

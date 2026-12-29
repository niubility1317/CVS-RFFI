"""Three-way calibration under explicitly simulated nomination, using registration only."""
import sys
from functools import lru_cache
import numpy as np
from experiments.pamf_phase2_practical.io import require

from . import aligned_bivariate as prev
from .aligned_bivariate import SHAPE,paired,parent,base,conditional
from . import aligned_cohort as cohort

SPACE=prev.SPACE+"-selection-v1"
CONTROL=("conditional","absolute","centered","innovation","joint_qda")
EXTRA=("selected_hit","selected_member","utility","flat","hard","two_dim","shared")
MODES=CONTROL+EXTRA+("budget_utility","budget_conditional","proxy_pair","proxy_center")
LINKS=tuple(m for m in CONTROL+EXTRA if m!="absolute")
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_utility"
OLD=12+2*len(prev.MODES)
PART=1+3*3+3*3*3


@lru_cache(maxsize=32)
def quadrature(n):
    nodes,weights=np.polynomial.legendre.leggauss((n+1)//2)
    return (nodes+1)*.5,weights*.5


def win_probabilities(scores):
    """Each name independently draws one score. Break ties uniformly, without RNG."""
    b,n,k=scores.shape
    p=np.empty((b,n))
    for j in range(n):
        rivals=np.delete(scores,j,axis=1)[:,None]
        anchor=scores[:,j,:,None,None]
        less=(rivals<anchor).mean(3)
        same=(rivals==anchor).mean(3)
        prob=less.prod(2)
        ties=(same>0).any(2)
        if ties.any():
            # For t tied opponents the polynomial integral is 1/(1+t).
            a,c=less[ties],same[ties]
            x,w=quadrature(n)
            prob[ties]=sum(weight*(a+v*c).prod(1) for v,weight in zip(x,w))
        p[:,j]=prob.mean(1)
    require(np.allclose(p.sum(1),1.,atol=1.e-9),"Invalid nomination probabilities")
    return p


def proxy(gram,cross,k):
    """Nearest kernel centroid of a subset, dropping the common probe norm."""
    n=len(gram)//k
    ids=np.arange(len(gram)).reshape(n,k)
    ii,jj=np.triu_indices(k,1)
    a,b=ids[:,ii],ids[:,jj]
    d=gram.diagonal()
    scores=cross[:,a]+cross[:,b]-(d[a]+2*gram[a,b]+d[b])*.25
    center=2*cross[:,ids].mean(2)-gram[ids[:,:,None],ids[:,None,:]].mean((1,2))
    return win_probabilities(scores),center


def evidence(raw):
    x=prev.coordinates(raw)
    other=x[:,:,0]-raw[:,:,cohort.MODES.index("strongest")]
    return np.concatenate((x,other[:,:,None]),axis=-1)


def weights(p):
    """Return hit, wrong-known and held-device masses. Last probe is always absent."""
    e,n,m=p.shape
    require(m+1==n and (p>=0).all() and np.allclose(p.sum(2),1.),"Invalid episodes")
    # One device-equivalent of uniform contamination prevents a missing role.
    q=(n*p+1./m)/(n+1)
    hit=np.eye(n,m)
    known=np.ones((n,m))
    known[-1]=0.
    return q[None,:]*np.stack((hit/m,(known-hit)/m,1-known))[:,None]/e


def fit(x,w,n):
    flat=x.reshape(-1,3)
    mass=w.reshape(3,-1)
    counts=mass.sum(1)
    normalized=mass/counts[:,None]
    mu=normalized@flat
    centered=flat[None]-mu[:,None]
    obs=(centered.transpose(0,2,1)*normalized[:,None])@centered
    target=np.diag(np.diag((counts[:,None,None]*obs).sum(0)/counts.sum()))
    effective=n*counts[:,None,None]
    cov=(effective*obs+3.*target)/(effective+3.)+1.e-10*np.eye(3)
    return np.r_[counts[0],mu.ravel(),cov.ravel()]


def log_density(x,rule,d=3,shared=False):
    means=rule[1:10].reshape(3,3)[:,:d]
    s=rule[10:].reshape(3,3,3)[:,:d,:d]
    if shared:
        s=np.repeat(s.mean(0,keepdims=True),3,axis=0)
    z=x[...,:d][...,None,:]-means
    return -.5*(np.einsum("...ci,cij,...cj->...c",z,np.linalg.inv(s),z)+np.linalg.slogdet(s)[1])


def mixture(logs,prior,reward):
    h,m,u=np.moveaxis(logs,-1,0)
    return np.logaddexp(h+np.log(prior*reward),m+np.log1p(-prior))-u-np.log1p((reward-1)*prior)


def ratios(x,rules):
    soft,flat,hard=rules
    ll=log_density(x,soft)
    def utility(rule,**kw):
        return mixture(log_density(x,rule,**kw),rule[0],6.)
    return np.stack((ll[...,0]-ll[...,2],mixture(ll,soft[0],1.),mixture(ll,soft[0],6.),
                     utility(flat),utility(hard),utility(soft,d=2),utility(soft,shared=True)),axis=-1)


def budget(score,w):
    # Reject only below the threshold. Ties at the boundary remain accepted.
    order=score.ravel().argsort()
    h,m,_=w.reshape(3,-1)[:,order]
    over=((h+m).cumsum()>.10)|(h.cumsum()>.02)
    return score.ravel()[order[over.argmax()]]


def meanscale(s,w):
    z=s.reshape(-1,s.shape[-1])
    def moments(mass):
        q=mass.ravel()/mass.sum()
        mu=q@z
        return mu,q@(z-mu)**2
    a,v=moments(w[0])
    b,u=moments(w[2])
    return (a+b)*.5,np.sqrt(.5*(v+u)+1.e-10)



def fit_episodes(gram,fields):
    n=len(fields)
    old,stats=cohort.calibrate(gram,fields)
    y=conditional.witness(fields.reshape(-1,*SHAPE))
    observations,probabilities,hard,raw_conditional=[],[],[],[]
    for h in range(n):
        for f in range(5):
            raw,g,cross=prev.episode_table(gram,y,n,h,f)
            p,center=proxy(g,cross,4)
            observations.append(evidence(raw))
            probabilities.append(p)
            top=center==center.max(1,keepdims=True)
            hard.append(top/top.sum(1,keepdims=True))
            raw_conditional.append(raw[:,:,cohort.MODES.index("conditional")])
    x=np.stack(observations)
    p=np.stack(probabilities)
    j=np.arange(n-1)
    paired_scores=np.stack((x[:,j,j,:2],x[:,-1,:,:2]),axis=1)
    previous,info=prev.paired_rule(old,stats,paired_scores,n)
    w=weights(p)
    rules=np.stack([fit(x,v,n) for v in (w,weights(np.full_like(p,1./(n-1))),weights(np.stack(hard)))])
    scores=ratios(x,rules)
    cut,scale=meanscale(scores,w)
    values=[scores[...,EXTRA.index("utility")],np.stack(raw_conditional)]
    limits=np.array([budget(a,w) for a in values])
    info.update(proxy_hit=float(p[:,j,j].mean()),regularized_hit=float(rules[0,0]),
                proxy_centers=rules[0,1:10].reshape(3,3).tolist(),limits=limits.tolist(),
                support_budgets=[[(w[i]*(a<cutoff)).sum().item() for i in range(3)]
                                 for a,cutoff in zip(values,limits)])
    return np.r_[previous,rules.ravel(),cut,scale,limits],info,x,p


def calibrate(gram,fields):
    rule,info,_,_=fit_episodes(gram,fields)
    return rule,info


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(OLD+3*PART+2*len(EXTRA)+2,) and np.isfinite(rule).all(),
                "Invalid nomination rule")
        super().__init__(bank,fields,rule[:OLD])
        self.rule=rule
        self.rules=rule[OLD:OLD+3*PART].reshape(3,PART)
        self.offset,self.slope=rule[OLD+3*PART:-2].reshape(2,-1)
        self.limits=rule[-2:]
        s=self.rules[:,10:].reshape(-1,3,3)
        require(((self.rules[:,0]>0)&(self.rules[:,0]<1)).all() and (self.slope>0).all()
                and np.allclose(s,s.transpose(0,2,1)) and (np.linalg.eigvalsh(s)>0).all(),
                "Invalid nomination covariance")

    def compute(self,x,z):
        cross,y=self.inputs(x,z)
        values,costs=self.fit.score(cross,y)
        raw=self.cohort.score(values,costs[1])
        evidence3=evidence(raw)
        return cross,raw,evidence3,ratios(evidence3,self.rules)

    def margins(self,x,z):
        return self.assemble(*self.compute(x,z))

    def assemble(self,cross,raw,q,s):
        controls=raw[:,:,[cohort.MODES.index(a) for a in prev.CONTROL]]
        old=np.concatenate((controls,prev.ratios(q[:,:,:2],self.mu,self.cov)),axis=2)
        original=((old-self.cut)/self.scale)[:,:,[prev.MODES.index(a) for a in CONTROL]]
        p,center=proxy(self.gate.gram.mean(0),cross,5)
        extra=(s-self.offset)/self.slope
        direct=np.stack((s[:,:,EXTRA.index("utility")]-self.limits[0],
                         raw[:,:,cohort.MODES.index("conditional")]-self.limits[1],
                         p-1./p.shape[1],center-center.mean(1,keepdims=True)),axis=2)
        return np.concatenate((original,extra,direct),axis=2)

    def deployed(self,x,z,j):
        i=EXTRA.index("utility")
        s=self.compute(x[None],z[None])[-1]
        return (s[0,j,i]-self.offset[i])/self.slope[i]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(prev.Bank):
    verifier="aligned_selection"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram.mean(0),fields)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)

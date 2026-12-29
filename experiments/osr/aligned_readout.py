"""Selection-aware verification using support-only raw C8 readouts and distance evidence."""
import sys
import numpy as np
from scipy.linalg import solve
from experiments.pamf_phase2_practical.io import require

from . import aligned_selection as prev
from .aligned_selection import SHAPE,paired,parent,base
from .aligned_bivariate import episode_indices

SPACE=prev.SPACE+"-readout-v1"
CONTROL=("conditional","joint_qda","utility","centered","innovation","absolute","proxy_pair","proxy_center")
EXTRA=("readout_qda","linear","linear_pair","linear_hit","linear_member","linear_three",
       "linear_raw","linear_restored")
MODES=CONTROL+EXTRA+("proxy_raw","proxy_restored","raw_kernel","raw_distance","budget_linear")
LINKS=CONTROL[:3]+EXTRA
ARMS=(("plane_margin","locked_plane")+MODES+tuple(a+"_link" for a in LINKS)
      +tuple("locked_"+a for a in LINKS))
PRIMARY="locked_linear"
OLD=prev.OLD+3*prev.PART+2*len(prev.EXTRA)+2
SIZE=OLD+prev.PART+6*(len(EXTRA)-1)+2*len(EXTRA)+1


def channels(x,offset):
    # The first eight mapped PAMF views have 64 active coordinates each.
    a=base.unit(x[:,offset:offset+8,:64].astype(float))
    sig=a[:,5:8].reshape(len(x),192)/np.sqrt(3.)
    parts=np.pad(a[:,:5],((0,0),(0,0),(0,128)))
    return np.concatenate((sig[:,None],parts),axis=1).transpose(1,0,2)


def gram(a,b):
    return a@b.transpose(0,2,1)


def standardized(x):
    return (x-x.mean(-1,keepdims=True))/np.sqrt(x.var(-1,keepdims=True)+1.e-10)


def competitors(z):
    lead=z.argmax(1)
    out=np.broadcast_to(z.max(1,keepdims=True),z.shape).copy()
    out[np.arange(len(z)),lead]=np.partition(z,-2,axis=1)[:,-2]
    return out


class Readout:
    """Dual within-device scatter correction and nonlinear local reconstruction."""
    def __init__(self,G,k):
        size=G.shape[-1]
        self.k=k
        n=size//k
        require(G.shape==(6,size,size) and size==k*n and k in (4,5) and n>=3,
                "Incomplete per-device kernels")
        target=np.repeat(np.eye(n),k,axis=0)
        mean=target/k
        eye=np.eye(size)
        h=eye-target@mean.T
        center=eye-1./size
        terms=[]
        for g in G:
            scatter=h@g@h
            df=n*(k-1)
            ridge=max(scatter.trace()/df,1.e-10)
            correction=h@solve(scatter+ridge*eye,h,assume_a="pos")
            op=eye-correction@g
            projected=g@op
            norms=(mean*(projected@mean)).sum(0)
            scatter_tx=np.maximum((projected.diagonal()@target-k*norms)/(k-1),0.)
            kernel=np.exp(-np.maximum(2.-2*g,0.))
            weights=solve(center@kernel@center+.1*eye,center@target,assume_a="pos")
            bias=(target-kernel@weights).mean(0)
            terms.append((correction,op@mean,norms,scatter_tx,weights,bias))
        self.factors=tuple(map(np.stack,zip(*terms)))

    def apply(self,cross,diag):
        correction,means,norms,var,weights,bias=self.factors
        qnorm=diag-((cross@correction)*cross).sum(-1)
        dist=np.maximum(qnorm[:,:,None]-2*(cross@means)+norms[:,None,:],0.)
        noise=var.mean(1)[:,None,None]*(1+1./self.k)
        absolute=(np.log(noise+1.e-10)-np.log(dist+1.e-10)).mean(0)
        local=np.exp(-np.maximum(2.-2*cross,0.))@weights+bias[:,None,:]
        local-=local.mean(2,keepdims=True)
        vote=standardized(var[:,None,:]/self.k-dist)+standardized(local)
        committee=vote.sum(0,keepdims=True)-vote
        top=committee==committee.max(2,keepdims=True)
        probability=(top/top.sum(2,keepdims=True)).mean(0)
        return probability,np.stack((absolute,competitors(absolute),local.mean(0)),axis=-1)


def episodes(x,n,offset):
    a=channels(x,offset)
    g=gram(a,a)
    diag=g.diagonal(axis1=1,axis2=2)
    prob,evidence=[],[]
    for h in range(n):
        for f in range(5):
            train,test=episode_indices(n,h,f)
            model=Readout(g[:,train][:,:,train],4)
            p,z=model.apply(g[:,test][:,:,train],diag[:,test])
            prob.append(p)
            evidence.append(z)
    return np.stack(prob),np.stack(evidence)


def linear(x,w,n,reward=6.,subset=slice(None)):
    z=x.reshape(-1,6)[:,subset]
    def moments(q):
        p=q.ravel()/q.sum()
        mu=p@z
        d=z-mu
        return mu,(d.T*p)@d
    a,s=moments(w[0] if reward is None else reward*w[0]+w[1])
    b,t=moments(w[2])
    cov=(s+t)*.5
    dim=len(a)
    reg=(n*cov+dim*np.diag(cov.diagonal()))/(n+dim)
    out=np.zeros(6)
    out[subset]=solve(reg+np.eye(dim)*1.e-10,a-b,assume_a="pos")
    return out


def decision(x,z,restored,model,directions):
    direct=np.concatenate((x,z),axis=-1)
    other=np.concatenate((x,restored),axis=-1)
    qda=prev.mixture(prev.log_density(x,model),model[0],6.)
    return np.concatenate((qda[...,None],direct@directions[:-1].T,
                           (other@directions[-1])[...,None]),axis=-1)


def calibrate(gram6,fields,features):
    n=len(fields)
    old,info,x,old_p=prev.fit_episodes(gram6.mean(0),fields)
    p,z=episodes(features,n,0)
    pr,r=episodes(features,n,21)
    w=prev.weights(p)
    model=prev.fit(x,w,n)
    raw=np.concatenate((x,z),axis=-1)
    paired=np.concatenate((x,r),axis=-1)
    directions=np.stack((linear(raw,w,n),linear(raw,prev.weights(old_p),n),
                         linear(raw,w,n,None),linear(raw,w,n,1.),
                         linear(raw,w,n,subset=slice(0,3)),linear(raw,w,n,subset=slice(3,6)),
                         linear(paired,w,n)))
    values=decision(x,z,r,model,directions)
    cut,scale=prev.meanscale(values,w)
    limit=prev.budget(values[...,1],w)
    j=np.arange(n-1)
    info.update(raw_hit=float(p[:,j,j].mean()),restored_hit=float(pr[:,j,j].mean()),
                readout_hit=float(model[0]),readout_centers=model[1:10].reshape(3,3).tolist(),
                linear_cut=float(limit),linear_direction=directions[0].tolist(),
                selected_budget=[float((v*(values[...,1]<limit)).sum()) for v in w])
    return np.r_[old,model,directions.ravel(),cut,scale,limit],info


class Model(prev.Model):
    modes=MODES

    def __init__(self,bank,fields,rule):
        require(rule.shape==(SIZE,) and np.isfinite(rule).all(),"Invalid readout calibration")
        super().__init__(bank,fields,rule[:OLD])
        self.rule=rule
        self.density=rule[OLD:OLD+prev.PART]
        self.directions=rule[OLD+prev.PART:-2*len(EXTRA)-1].reshape(-1,6)
        self.middle,self.spread=rule[-2*len(EXTRA)-1:-1].reshape(2,-1)
        self.limit=rule[-1]
        cov=self.density[10:].reshape(3,3,3)
        require(0.<self.density[0]<1. and (self.spread>0).all()
                and np.allclose(cov,cov.transpose(0,2,1)) and (np.linalg.eigvalsh(cov)>0).all(),
                "Invalid readout density")
        self.components=[]
        for offset in (0,21):
            a=channels(self.gate.bank,offset)
            self.components.append((a,Readout(gram(a,a),5)))

    def read(self,x,index):
        bank,model=self.components[index]
        a=channels(x,21*index)
        return model.apply(gram(a,bank),(a*a).sum(2))

    def margins(self,x,z):
        previous=self.compute(x,z)
        controls=self.assemble(*previous)[:,:,[prev.MODES.index(a) for a in CONTROL]]
        p,u=self.read(x,0)
        r,v=self.read(x,1)
        s=decision(previous[2],u,v,self.density,self.directions)
        extra=(s-self.middle)/self.spread
        diagnostic=np.stack((p-1./p.shape[1],r-1./r.shape[1],u[:,:,2],u[:,:,0],s[:,:,1]-self.limit),axis=2)
        return np.concatenate((controls,extra,diagnostic),axis=2)

    def deployed(self,x,z,j):
        _,raw=self.read(x[None],0)
        q=self.compute(x[None],z[None])[2]
        score=np.r_[q[0,j],raw[0,j]]@self.directions[0]
        return (score-self.middle[1])/self.spread[1]


def update(previous,plane,z):
    return base.update(previous,plane,z,modes=MODES,linked=LINKS,arms=ARMS)


class Bank(prev.Bank):
    verifier="aligned_readout"
    space=SPACE
    arms=ARMS
    model_type=Model
    combine=staticmethod(update)

    def fit_rule(self,bank,fields):
        return calibrate(bank.gate.gram,fields,bank.gate.bank)

    def make_model(self,bank,fields,rule):
        return Model(bank,fields,rule)


if __name__=="__main__":
    base.run(*sys.argv[1:],bank_type=Bank)

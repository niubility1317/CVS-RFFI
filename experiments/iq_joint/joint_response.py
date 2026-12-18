"""Predict frozen identity outcomes on the actual joint time/frequency interventions."""
import torch
from torch import nn
from torch.nn import functional as F
import step_response as local
from risk_field import FOLDS,FoldLinear
from panel import JOINT_RESPONSE_ARMS as ARMS

AXIS=(0.,-.5,.5,1.)
GRID=((0,0.,0.),)+tuple((k,t,f) for k in range(2) for t in AXIS for f in AXIS if t or f)
N=len(GRID)
TIME=[GRID.index((k,t,0.)) if t else 0 for k,t,f in GRID]
FREQ=[GRID.index((k,0.,f)) if f else 0 for k,t,f in GRID]
CONTROL=GRID.index((0,1.,1.))
RULES=("add","joint","time","freq","natural","replay","relative","continuous")
FEATURES=2048+2*16*4*3+32+1


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    i,j=divmod(ARMS.index(key),8)
    return dict(branches=(0,2,7,7)[i],noise=i==3,rule=RULES[j])


def extend(scores,atoms,full):
    # Retain the original blend when available. Otherwise propose one exploratory
    # shape at comparable scale; the zero action remains in the final grid.
    base=local.weights("unit_norm" if full else "signed_norm",scores,atoms)
    enabled=base.ne(0).any(1)
    u=scores[:,:,1:,:,0]
    lower=u.mean(0)-u.std(0,unbiased=False)
    if full:
        lower=lower[:,:,-1:]
    values,ix=lower.max(2)
    step=values.new_tensor((1.,) if full else local.LENGTHS)[ix]
    centered=values-values.mean(1,True)
    soft=(centered/centered.square().mean(1,True).sqrt().clamp_min(1.e-5)).softmax(1)
    proposed=F.pad(step*soft,(1,0))
    wave=(proposed[:,:,None]*atoms).sum(1)
    width=wave.abs().square().mean(1,True).sqrt()
    amplitude=atoms[:,1:].abs().square().mean(2).sqrt()*step.abs()
    goal=amplitude.gather(1,values.argmax(1,keepdim=True))
    scale=torch.where(width>1.e-12,goal/width.clamp_min(1.e-12),torch.zeros_like(goal))
    return torch.where(enabled[:,None],base,proposed*scale),enabled


def design(iq,atoms,natural,hard):
    a,active=extend(natural,atoms,True)
    b,_=extend(hard,atoms,False)
    family=torch.stack((a,b),1)
    grid=a.new_tensor(GRID)
    group=family.index_select(1,grid[:,0].long())
    w=torch.cat((group[:,:,:9]*grid[None,:,1:2],group[:,:,9:]*grid[None,:,2:3]),2)
    def summary(score):
        u,p=score[:,:,1:].unbind(-1)
        return torch.stack((u.mean(0),u.std(0,unbiased=False),p.mean(0)),-1).flatten(1)
    x=torch.cat((iq,summary(natural),summary(hard),family[:,:,1:].flatten(1),
                 active[:,None].to(iq)),1)
    return x,w,active.long()*CONTROL


def render(z,atoms,weights):
    return z[:,None]+torch.bmm(weights.to(atoms.dtype),atoms)


class Surface(nn.Module):
    def __init__(self):
        super().__init__()
        self.state=nn.Sequential(FoldLinear(FEATURES,192),nn.SiLU(),FoldLinear(192,128),nn.SiLU())
        self.noise=FoldLinear(128,N*2)
        self.adjust=FoldLinear(N*2,128)
        self.output=FoldLinear(128,N*12)

    def forward(self,x):
        h=self.state(x[None].expand(FOLDS,-1,-1))
        d=self.noise(h)
        y=self.output(h+self.adjust(d.tanh()))
        return y.view(FOLDS,len(x),N,12),d.view(FOLDS,len(x),N,2)


def objective(outputs,obs,stable,ref,rx,cfg,*,pairs=24):
    logits,noise=outputs
    n=len(obs)
    hit=obs[:,:,0]
    row=torch.arange(n,device=obs.device)
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    def reduce(x):
        return (x*mask).sum(1)/mask.sum(1)
    def events(j,base):
        delta=hit-base[:,None]
        def bce(score,truth,boost):
            return F.binary_cross_entropy_with_logits(score,truth[None].expand_as(score),
                  reduction="none",pos_weight=score.new_tensor(boost))
        event=bce(logits[...,j],delta.abs(),local.nd.BOOST)
        direction=bce(logits[...,j+1],delta.relu(),1.)*delta.abs()[None]*local.nd.BOOST
        return reduce((event+direction).mean(2))
    start=events(0,hit[:,0])
    control=events(2,hit[row,ref])
    diff=obs[:,:,1:]-obs[:,:1,1:]
    target=(diff*obs.new_tensor([1.]+[32.]*7)).tanh()
    loss=(logits[...,4:].tanh()-target[None]).square()
    gap=reduce(loss[...,0].mean(2))
    count=cfg["branches"]
    feature=reduce(loss[...,1:1+max(count,1)].mean((2,3)))
    effect=obs[:,:,:2]-stable
    target=torch.stack((effect[...,0],effect[...,1].tanh()),2)
    error=noise.tanh()-target[None]
    scale=obs.new_tensor([8.,1.])
    counter=reduce((error.square()*scale).mean((2,3)))
    a,b=slice(0,pairs),slice(pairs,2*pairs)
    both=mask[:,a]*mask[:,b]
    delta=((error[:,a]-error[:,b]).square()*scale).mean((2,3))
    pair=(delta*both).sum(1)/both.sum(1)
    total=.5*(start+control)+.25*gap+(.5 if count else 0.)*feature
    total=total+float(cfg["noise"])*(.5*counter+.25*pair)
    return total.sum(),torch.stack([v.mean() for v in (total,start,control,gap,feature,counter,pair)]).detach()


def decision(rule,scores,ref):
    # Compare the true joint surface with the sum of its two measured axes.
    base,relative=scores.unbind(-1)
    base=base.clone()
    base[:,:,0]=0
    if rule=="add":
        base=base[:,:,TIME]+base[:,:,FREQ]
    if rule=="relative":
        base=relative.scatter(2,ref[None,:,None].expand(len(relative),-1,1),0.)
    u=base.mean(0)-base.std(0,unbiased=False)
    if rule in ("time","freq","natural","replay"):
        grid=u.new_tensor(GRID)
        ok={"time":grid[:,2]==0,"freq":grid[:,1]==0,
            "natural":grid[:,0]==0,"replay":grid[:,0]==1}[rule]
        ok[0]=True
        u=u.masked_fill(~ok[None],-torch.inf)
    if rule=="continuous":
        mass=u.relu().square()
        scale=mass.sum(1,True)
        return torch.where(scale>0,mass/scale.clamp_min(1.e-30),
                           F.one_hot(torch.zeros_like(ref),N).to(u))
    best,idx=u.max(1)
    if rule=="relative":
        idx=torch.where(best>0,idx,ref)
    return F.one_hot(idx,N).to(u)


def choose(key,z,options,scores):
    atoms,weights,ref=options
    policy=decision(config(key)["rule"],scores,ref)
    w=(policy[:,:,None]*weights).sum(1)
    return z+(w[:,:,None]*atoms).sum(1),w


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.parent=local.Parent("SRK1",n)
        self.natural=local.Curve()
        self.hard=local.Curve()
        self.head=Surface()

    @torch.no_grad()
    def prepare(self,y):
        z=self.parent(y)
        waves,coherence=local.nd.transplant(y,z)
        atoms=waves[:,local.BASIS:]-z[:,None]
        x=local.nd.local_features(y,z,waves,coherence)
        iq=local.nd.waveform(self.parent.library.dsp,y,z)
        def measure(net):
            return torch.stack(local.nd.expected(net(x,iq)[0]),-1)
        ctx,w,ref=design(iq,atoms,measure(self.natural),measure(self.hard))
        return z,(atoms,w,ref),ctx

    @torch.no_grad()
    def proposals(self,y):
        z,options,x=self.prepare(y)
        q=self.head(x)[0]
        scores=torch.stack((local.nd.expected(q)[0],local.nd.expected(q[...,2:])[0]),-1)
        return z,options,scores

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

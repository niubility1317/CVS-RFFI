"""Separate possible fingerprint directions before selecting a move from one IQ packet."""
import torch
from torch import nn
from torch.nn import functional as F
from direction_student import Analysis,Block,Parent,rms
from panel import MULTI_DIRECTION_ARMS as ARMS

K=4
RULES=("mixture","winner","equal","selective")


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown multiple direction row")
    return ARMS[ARMS.index(key)&~3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def config(key):
    i=ARMS.index(first(key))//4
    return dict(specialists=bool(i&1),protect=bool(i&2),simulate=bool(i&4),
                rule=RULES[ARMS.index(key)%4])


class FieldNet(nn.Module):
    """Two predicted physical differences feed a residual bottleneck in every arm."""
    def __init__(self):
        super().__init__()
        w=128
        self.embed=nn.Linear(64,w)
        self.local=nn.Parameter(torch.randn(1,1,16,w)*.01)
        self.views=nn.Parameter(torch.randn(1,6,1,w)*.01)
        self.encoder=nn.Sequential(Block(w,1),Block(w,2),nn.LayerNorm(w))
        self.noise=nn.Linear(w,64)
        self.adapter=nn.Sequential(nn.Linear(64,16,bias=False),nn.SiLU(),nn.Linear(16,w,bias=False))
        self.context=nn.Sequential(Block(w,4),Block(w,8),nn.LayerNorm(w))
        self.basis=nn.Linear(w,32*K)
        self.condition=nn.Linear(2*w,16*K)
        self.down=nn.Linear(w,16,bias=False)
        self.up=nn.Linear(16,32,bias=False)
        self.read=nn.Sequential(nn.Linear(2*w,w),nn.SiLU(),nn.Linear(w,K+2))
        self.register_buffer("center",torch.zeros(()))

    def forward(self,obs,prior):
        b,s=obs.shape[:2]
        a=torch.cat((obs,prior),2).reshape(b,s,4,16,16).transpose(2,3).flatten(3)
        h=self.encoder(self.embed(a)+self.local+self.views[:,:s])
        est=self.noise(h)
        h=self.context(h+self.adapter(est))
        pooled=torch.cat((h.mean((1,2)),h.amax((1,2))),1)
        condition=self.condition(pooled).reshape(b,1,1,K,16).tanh()
        expert=self.basis(h).view(b,s,16,K,32)+self.up(self.down(h).unsqueeze(3)*condition)
        fields=expert.reshape(b,s,16,K,2,16).permute(0,3,1,4,2,5).flatten(-2)
        physical=est.reshape(b,s,16,2,2,16).permute(0,3,1,4,2,5).flatten(-2)
        value=self.read(pooled)
        return fields,value[:,:K],value[:,K],self.center+value[:,K+1],physical


def balanced(cost,mask,label):
    # Equal weight for each represented paired-clean pseudo-class, not TX truth.
    use=mask.to(cost.dtype)
    count=((label[:,None]==label[None]).to(cost.dtype)*use[None]).sum(1)
    weights=use/count.clamp_min(1)
    return (cost*weights).sum()/weights.sum().clamp_min(1)


def objective(pred,target,need,size,confidence,label,physical,cfg):
    fields,routes,logit,estimate,effects=pred
    u=F.normalize(fields.flatten(2),dim=2,eps=1.e-12)
    v=F.normalize(target.flatten(1),dim=1,eps=1.e-12)
    fit=(u*v[:,None]).sum(2)
    mix=routes.softmax(1)
    expected=(mix[:,:,None]*u).sum(1)
    unit=F.normalize(expected,dim=1)
    similarity=(unit*v).sum(1)
    loss=1-fit.mean(1)
    if cfg["specialists"]:
        peak,winner=fit.max(1)
        # Winner assignment exists only in training. Others receive a small common term.
        ce=F.cross_entropy(routes,winner,reduction="none")
        loss=.9*(1-peak)+.1*loss+.1*ce
    align=(loss+.25*(1-similarity))*confidence
    repair=(align*need).sum()/need.sum().clamp_min(1)
    protect=repair.new_zeros(())
    if cfg["protect"]:
        repair=balanced(align,need,label)
        # Losing margin on a currently matching observation is an adverse direction.
        adverse=(-similarity).relu()+.25*(-fit).relu().mean(1)
        protect=balanced(adverse*confidence,~need,label)
    prob=F.binary_cross_entropy_with_logits(logit,need.float())
    size_err=F.smooth_l1_loss(estimate,size,reduction="none")
    mag=(size_err*need).sum()/need.sum().clamp_min(1)
    a,b=slice(0,24),slice(24,48)
    both=(need[a]&need[b]).float()
    gap=1-(v[a]*v[b]).sum(1)
    change=((unit[a]-unit[b])*(v[a]-v[b])).sum(1)
    pair=((.25*gap-change).relu()*both).sum()/both.sum().clamp_min(1)
    switch=need[a].float()-need[b].float()
    pair=pair+((1-switch*(logit[a]-logit[b])).relu()*switch.abs()).sum()/switch.abs().sum().clamp_min(1)
    aux=repair.new_zeros(())
    if cfg["simulate"]:
        # Current additive observation and SFD11 response to removing exactly that noise.
        error=(effects-physical).flatten(2)
        scale=physical.flatten(2).square().mean(2).detach()
        aux=(error.square().mean(2)/(.1+scale)).mean()
        aux=aux+.5*((error[a]-error[b]).square().mean(2)/(.1+scale[a]+scale[b])).mean()
    total=repair+.5*protect+.25*mag+.5*prob+.2*pair+.25*aux
    return total,torch.stack((total,repair,protect,mag,prob,pair,aux)).detach()


def select(rule,z,directions,p,log_size,weights):
    if rule=="equal":
        weights=torch.full_like(weights,1./K)
    elif rule=="winner":
        weights=F.one_hot(weights.argmax(1),K).to(weights)
    elif rule=="selective":
        p=(p>=.5).to(p.dtype)
    elif rule!="mixture":
        raise ValueError("Unknown direction rule")
    vector=(directions*weights[:,:,None]).sum(1)
    size=p*log_size.clamp(-18.,0.).exp()
    return z+rms(z)*size[:,None]*vector/rms(vector)


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.cfg=config(key)
        self.base=Parent("NRE0",n)
        self.dsp=Analysis(n)
        self.head=FieldNet()

    @torch.no_grad()
    def proposals(self,y):
        z=self.base.baseline(y)
        obs=self.dsp(y/rms(y))
        directions=[]
        with torch.inference_mode(False),torch.enable_grad():
            u=z.detach().clone().requires_grad_(True)
            prior=self.dsp(u)
            with torch.no_grad():
                fields,routes,logit,size,_=self.head(obs,prior.detach())
            for i in range(K):
                # Local pullback through the fixed signal transform only.
                d=torch.autograd.grad(prior,u,fields[:,i],retain_graph=i+1<K)[0]
                directions.append(d/d.abs().square().mean(1,True).sqrt().clamp_min(1.e-15))
        return z,torch.stack(directions,1),logit.sigmoid(),size,routes.softmax(1)

    def forward(self,y):
        return select(self.cfg["rule"],*self.proposals(y))

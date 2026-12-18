"""Estimate gain, harm and a wrong-to-wrong change for an actual IQ move."""
import math
import torch
from torch import nn
from torch.nn import functional as F
import twin_policy as prior
from risk_field import FOLDS,FoldLinear
from panel import SWITCH_COST_ARMS as ARMS

N=prior.N
D=16*5+17+2
BOOST=8.
RULES=("base_time","blend_time","switch_time","combined_time",
       "support_time","combined_matched","combined_direction","combined_all")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+8]


def config(key):
    i,j=divmod(ARMS.index(key),8)
    return dict(branches=7,noise=True,twins=True,protect=True,
                geometry=bool(i%2),directed=i>=2,rule=RULES[j])


def describe(y,z,options):
    atoms,w,ref=options
    row=torch.arange(len(y),device=y.device)
    # All descriptors use the packet's own IQ and the deployable reference edit.
    ctrl=w[row,ref]
    delta=w-ctrl[:,None]
    anchor=z+(ctrl[:,:,None]*atoms).sum(1)
    rms=prior.joint.local.nd.rms
    u=y/rms(y)
    v=anchor/rms(anchor)
    change=torch.bmm(delta.to(atoms.dtype),atoms)/rms(anchor)[:,None]
    level=change.abs().square().mean(2,True).sqrt()
    unit=change/level.clamp_min(1.e-8)
    def patch(raw,base,step):
        c=step.reshape(len(y),N,8,-1)
        a=raw.reshape(len(y),1,8,-1)
        b=base.reshape(len(y),1,8,-1)
        s=(a.conj()*c).mean(3)
        t=(b.conj()*c).mean(3)
        power=c.abs().square().mean(3).log1p()
        return torch.stack((s.real,s.imag,t.real,t.imag,power),-1).flatten(2)
    fft=prior.joint.local.nd.spectrum
    peak=change.abs().amax(2,True)
    return torch.cat((patch(u,v,unit),patch(fft(u),fft(v),fft(unit)),delta.tanh(),
                      (level*100).log1p(),(peak*10).log1p()),2)


class SwitchSurface(nn.Module):
    def __init__(self,geometry):
        super().__init__()
        self.prior=prior.TwinSurface()
        self.geometry=geometry
        self.encode=nn.Sequential(FoldLinear(D+N+1,64),nn.SiLU(),FoldLinear(64,64))
        self.context=FoldLinear(18,64)
        self.score=nn.Sequential(FoldLinear(128,64),nn.SiLU(),FoldLinear(64,4))

    def forward(self,x,features,ref):
        out=self.prior(x)
        b=len(x)
        identity=torch.eye(N,device=x.device,dtype=x.dtype)[None].expand(b,-1,-1)
        is_ref=F.one_hot(ref,N).to(x)[:,:,None]
        geo=features if self.geometry else torch.zeros_like(features)
        token=torch.cat((geo,identity,is_ref),2).flatten(0,1)
        local=self.encode(token[None].expand(FOLDS,-1,-1)).view(FOLDS,b,N,64)
        state=torch.cat(out,3).flatten(1,2)
        h=F.silu(local+self.context(state).view(FOLDS,b,N,64))
        anchor=h[:,torch.arange(b,device=x.device),ref][:,:,None]
        pair=torch.cat((h,h-anchor),3).flatten(1,2)
        return out,self.score(pair).view(FOLDS,b,N,4)


def switch_value(logits):
    event=(logits[...,0]-math.log(BOOST)).sigmoid()
    probs=logits[...,1:].softmax(3)
    return event*(probs[...,0]-probs[...,1])


def scores(out,ref):
    core,q=out
    base,shared,diff=prior.utilities(core,ref).unbind(-1)
    blend=.5*(base+shared+diff)
    return torch.stack((base,blend,switch_value(q)),-1)


def directional_cost(prob,advantage,source,dest,mask,nclass,directed):
    movement=source[:,None]!=dest
    value=advantage-.1*(movement&(advantage==0)).float()
    gain=prob*value[None]*mask[:,:,None]
    count=mask.sum(1)
    net=gain.sum((1,2))/count
    if not directed:
        return net,(-net).relu()
    # Each edge is an ordered pair of frozen predictions, independent of corpus IDs.
    edge=source[:,None]*nclass+dest
    summed=prob.new_zeros(FOLDS,nclass*nclass)
    summed.scatter_add_(1,edge.flatten()[None].expand(FOLDS,-1),gain.flatten(1))
    return net,(-summed).relu().sum(1)/count


def objective(out,obs,stable,ref,rx,clean,proposals,weights,cfg):
    prior_loss,stats=prior.objective(out[0],obs,stable,ref,rx,clean,proposals,weights,cfg)
    hit=obs[:,:,0]
    dest=proposals.argmax(2)
    source=dest.gather(1,ref[:,None]).flatten()
    switch=dest!=source[:,None]
    advantage=hit-hit.gather(1,ref[:,None])
    kind=torch.where(advantage>0,0,torch.where(advantage<0,1,2))
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    logits=out[1]
    event=F.binary_cross_entropy_with_logits(logits[...,0],switch.float()[None].expand(FOLDS,-1,-1),
                                      reduction="none",pos_weight=obs.new_tensor(BOOST))
    fate=F.cross_entropy(logits[...,1:].permute(0,3,1,2),kind[None].expand(FOLDS,-1,-1),
                         reduction="none")
    classification=((event+BOOST*fate*switch[None]).mean(2)*mask).sum(1)/mask.sum(1)
    _,blend,signed=scores(out,ref).unbind(-1)
    val=(.5*(blend+signed)).scatter(2,ref[None,:,None].expand(FOLDS,-1,1),0.)
    prob=(24.*val).softmax(2)
    net,cost=directional_cost(prob,advantage,source,dest,mask,clean.size(1),cfg["directed"])
    total=prior_loss+(.5*classification+4.*(cost-net)).sum()
    stats[0]=total.detach()/FOLDS
    return total,torch.cat((stats,torch.stack([t.mean() for t in (classification,net,cost)]).detach()))


def select(values,ref,rule):
    base,blend,switch=values.unbind(-1)
    combined=.5*(blend+switch)
    raw={"base_time":base,"blend_time":blend,"switch_time":switch}.get(rule,combined)
    def centered(q):
        return q.scatter(2,ref[None,:,None].expand(len(q),-1,1),0.)
    def lower(q):
        return q.mean(0)-q.std(0,unbiased=False)
    q=centered(raw)
    value=lower(q)
    if rule=="support_time":
        value=torch.minimum(lower(centered(blend)),lower(centered(switch)))
    choices=[0,*prior.TIME]
    if rule=="combined_matched":
        choices.extend(range(prior.joint.N,N))
    elif rule=="combined_all":
        choices=list(range(N))
    ids=ref.new_tensor(choices)
    best,ix=value.index_select(1,ids).max(1)
    selected=torch.where(best>0,ids[ix],ref)
    if rule!="combined_direction":
        return selected
    i=(ix-1).clamp_min(0)
    alt=torch.stack((selected,prior.joint.N+i,prior.joint.N+len(prior.TIME)+i),1)
    options=q.gather(2,alt[None].expand(len(q),-1,-1))
    diff=lower(options-options[:,:,:1])
    result=alt.gather(1,diff.argmax(1,keepdim=True)).flatten()
    return torch.where((best>0)&(ix>0),result,selected)


def choose(key,z,options,values):
    atoms,w,ref=options
    index=select(values,ref,config(key)["rule"])
    selected=w[torch.arange(len(z),device=z.device),index]
    return z+(selected[:,:,None]*atoms).sum(1),selected


class Recovery(prior.Recovery):
    def __init__(self,key,n):
        super().__init__(prior.ARMS[0],n)
        self.key=key
        self.head=SwitchSurface(config(key)["geometry"])

    @torch.no_grad()
    def proposals(self,y):
        z,opt,ctx=self.prepare(y)
        desc=describe(y,z,opt) if self.head.geometry else ctx.new_zeros(len(y),N,D)
        return z,opt,scores(self.head(ctx,desc,opt[2]),opt[2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

"""Learn the response of a frozen waveform family to changes within one packet."""
import torch
from torch import nn
from torch.nn import functional as F
from detail_residual import render_pair,rms
from fingerprint_experts import Recovery as Experts
from risk_field import FOLDS,FoldLinear
from joint_response import FEATURES as CONTEXT
from panel import MARGIN_TRANSFER_ARMS as ARMS

N=6
STATE=CONTEXT+1024
LOCAL=1024+16*3+N
BOOST=32.
RULES=("mean","lower","protected","forward")


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+4]


def config(key):
    i,j=divmod(ARMS.index(key),4)
    return dict(dense=i>=1,conditional=i>=2,twins=i>=3,rule=RULES[j])


def signed(edits):
    return torch.stack((edits,-edits),2).flatten(1,2)


def code(dsp,waves):
    z=torch.cat([dsp(q) for q in waves.split(96)])
    return torch.cat((z[:,0],z.mean(1)-z[:,0]),1).flatten(1)


def describe(ctx,a,edits,dsp,*,absolute=None):
    ref=code(dsp,a)
    waves=a[:,None]+edits if absolute is None else absolute
    moved=code(dsp,waves.flatten(0,1)).reshape(len(a),N,1024)
    change=moved-ref[:,None]
    scale=rms(a)
    u=(a/scale).reshape(len(a),1,16,-1)
    d=(edits/scale[:,None]).reshape(len(a),N,16,-1)
    overlap=(u.conj()*d).mean(-1)
    energy=d.abs().square().mean(-1).sqrt()
    local=torch.cat((overlap.real,overlap.imag,energy),2)
    actions=torch.eye(N,device=a.device)[None].expand(len(a),-1,-1)
    # Normalize changes within a packet, preserving the sign and relative edit sizes.
    norm=change.square().mean((1,2),True).clamp_min(1.e-8).sqrt()
    effect=torch.cat(((change/norm).clamp(-8.,8.),(50.*local).clamp(-5.,5.),actions),2)
    x=torch.cat((F.layer_norm(ctx,(CONTEXT,)),F.layer_norm(ref,(1024,))),1)
    return x.clamp(-8.,8.),effect


class Response(nn.Module):
    """A fold-specific bilinear interaction between the observed state and each candidate."""
    def __init__(self):
        super().__init__()
        self.packet=nn.Sequential(FoldLinear(STATE,192),nn.SiLU(),FoldLinear(192,128))
        self.edit=FoldLinear(LOCAL,128)
        self.effects=nn.Sequential(FoldLinear(384,96),nn.SiLU(),FoldLinear(96,10))
        self.status=nn.Sequential(FoldLinear(128,64),nn.SiLU(),FoldLinear(64,20))

    def forward(self,x,delta):
        h=self.packet(x[None].expand(FOLDS,-1,-1))
        d=self.edit(delta.flatten(0,1)[None].expand(FOLDS,-1,-1)).reshape(FOLDS,len(x),N,128)
        context=h[:,:,None].expand_as(d)
        joint=torch.cat((d,context,d*context),3)
        return self.effects(joint.flatten(1,2)).reshape(FOLDS,len(x),N,10),self.status(h)


def probabilities(logits):
    bias=torch.full_like(logits,BOOST)
    bias[...,0]=1.
    return (logits-bias.log()).softmax(-1)


def prediction(output,cfg):
    local,status=output
    p=probabilities(local[...,:3])
    fix,harm=p[...,1],p[...,2]
    opportunity=probabilities(status[...,:4])
    if cfg["conditional"]:
        gain=opportunity[:,:,1:2]*local[...,6].sigmoid()
        injury=opportunity[:,:,2:3]*local[...,7].sigmoid()+opportunity[:,:,3:4]
        fix=.5*(fix+gain)
        harm=.5*(harm+injury)
    score=fix-harm
    if cfg["dense"]:
        soft=local[...,4].tanh()
        if cfg["twins"]:
            soft=.5*(soft+local[...,8].tanh()+local[...,9].tanh())
        score=score+.1*soft+.01*local[...,3].tanh()
    return torch.stack((score,harm,opportunity[:,:,1:2].expand_as(score),
                        opportunity[:,:,3:4].expand_as(score)),3)


def select(key,scores):
    cfg=config(key)
    rule=cfg["rule"]
    value,harm,gain,fatal=scores.unbind(-1)
    if rule in ("protected","forward"):
        value=value-.25*harm
    score=value.mean(0)
    if rule!="mean":
        score=score-value.std(0,unbiased=False)
    if rule=="forward":
        score=score.masked_fill(torch.arange(N,device=score.device)[None]%2==1,-torch.inf)
    best,index=score.max(1)
    take=best>0.
    if rule in ("protected","forward") and cfg["conditional"]:
        take=take&(gain[:,:,0].mean(0)>fatal[:,:,0].mean(0))
    return torch.where(take,index+1,0)


def choose(key,a,edits,scores):
    idx=select(key,scores)
    delta=edits[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,a+delta,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        first(key)
        self.key=key
        self.experts=Experts("FPE12",n)
        self.risk=Response()

    @torch.no_grad()
    def observe(self,y):
        base=self.experts.parent
        z,opt,ctx=base.prepare(y)
        a,b=render_pair(z,opt,base.value(ctx,opt[2]))
        edits=signed(self.experts.editor(y,a,b)[0])
        x,dx=describe(ctx,a,edits,base.parent.library.dsp)
        return a,edits,x,dx

    @torch.no_grad()
    def proposals(self,y):
        a,edits,x,dx=self.observe(y)
        return a,edits,prediction(self.risk(x,dx),config(self.key))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

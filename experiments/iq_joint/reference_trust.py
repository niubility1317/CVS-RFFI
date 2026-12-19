"""Estimate per-sign action risk separately; teachers are used only in training."""
import torch
from torch import nn
import margin_transfer as prev
from margin_transfer import FOLDS,N,BOOST,FoldLinear,probabilities
from panel import REFERENCE_TRUST_ARMS as ARMS

RULES=prev.RULES


def first(key):
    return ARMS[ARMS.index(key)//4*4]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def config(key):
    i,j=divmod(ARMS.index(key),4)
    return dict(reference=("reweight","mixture","hard","mixture")[i],split_sign=i>=2,
                dense=True,conditional=True,twins=True,rule=RULES[j])


class SignedResponse(prev.Response):
    """Shared logit centre with learned opposite offsets for forward and reverse actions."""
    def __init__(self):
        super().__init__()
        self.offset=FoldLinear(128,4)
        nn.init.zeros_(self.offset.weight)
        nn.init.zeros_(self.offset.bias)

    def forward(self,x,delta):
        h=self.packet(x[None].expand(FOLDS,-1,-1))
        d=self.edit(delta.flatten(0,1)[None].expand(FOLDS,-1,-1)).reshape(FOLDS,len(x),N,128)
        context=h[:,:,None].expand_as(d)
        joint=torch.cat((d,context,d*context),3)
        effect=self.effects(joint.flatten(1,2)).reshape(FOLDS,len(x),N,10)
        state=self.status(h)
        shift=self.offset(h)
        return effect,torch.cat((state[:,:,:4]+shift,state[:,:,:4]-shift,state[:,:,4:]),2)


def status_logits(state,split):
    count=2 if split else 1
    return state[...,:4*count].reshape(*state.shape[:2],count,4),state[...,4*count:]


def prediction(output,cfg):
    if not cfg["split_sign"]:
        return prev.prediction(output,cfg)
    local,state=output
    p=probabilities(local[...,:3])
    sign=probabilities(status_logits(state,True)[0]).repeat(1,1,N//2,1)
    opportunity=sign[...,1]
    fatal=sign[...,3]
    gain=opportunity*local[...,6].sigmoid()
    injury=sign[...,2]*local[...,7].sigmoid()+fatal
    fix=.5*(p[...,1]+gain)
    harm=.5*(p[...,2]+injury)
    soft=.5*(local[...,4].tanh()+local[...,8].tanh()+local[...,9].tanh())
    value=fix-harm+.1*soft+.01*local[...,3].tanh()
    return torch.stack((value,harm,opportunity,fatal),3)


def select(key,scores):
    rule=config(key)["rule"]
    value,harm,gain,fatal=scores.unbind(-1)
    guarded=rule in ("protected","forward")
    if guarded:
        value=value-.25*harm
    score=value.mean(0)
    if rule!="mean":
        score=score-value.std(0,unbiased=False)
    if guarded:
        score=score.masked_fill(gain.mean(0)<=fatal.mean(0),-torch.inf)
    if rule=="forward":
        score=score.masked_fill(torch.arange(N,device=score.device)[None]%2==1,-torch.inf)
    best,index=score.max(1)
    return torch.where(best>0.,index+1,0)


def choose(key,a,edits,scores):
    idx=select(key,scores)
    delta=edits[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,a+delta,a),idx[:,None].float()


class Recovery(prev.Recovery):
    def __init__(self,key,n):
        nn.Module.__init__(self)
        self.key=key
        self.experts=prev.Experts("FPE12",n)
        self.risk=SignedResponse() if config(key)["split_sign"] else prev.Response()

    @torch.no_grad()
    def proposals(self,y):
        a,edits,x,d=self.observe(y)
        return a,edits,prediction(self.risk(x,d),config(self.key))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

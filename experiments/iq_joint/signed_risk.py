"""Factor repair and harm by prior agreement and compare opposite signs within a packet."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from action_value import ACTIONS,BOOST,FEATURES,FOLDS,FoldLinear,Proposals
from panel import SIGNED_RISK_ARMS as ARMS

BINS=16


def first(key):
    if key not in ARMS:
        raise ValueError("Unknown signed risk arm")
    return ARMS[ARMS.index(key)&~3]


def group(key):
    i=ARMS.index(first(key))
    return ARMS[i:i+4]


def config(key):
    first(key)
    fit,rule=divmod(ARMS.index(key),4)
    return dict(factor=fit!=1,related=fit!=0,ranking=fit==3,calibrate=bool(rule&2),sign_guard=bool(rule&1))


class Risk(nn.Module):
    """All leading dimensions are independent receiver-fold networks."""
    def __init__(self,key):
        super().__init__()
        cfg=config(key)
        self.factor=cfg["factor"]
        self.related=cfg["related"]
        self.block=nn.Sequential(FoldLinear(FEATURES,96),nn.SiLU(),FoldLinear(96,96),nn.SiLU())
        self.read=nn.Sequential(FoldLinear(192,64),nn.SiLU(),FoldLinear(64,4))
        if self.related:
            self.curve=nn.Sequential(FoldLinear(4*96,96),nn.SiLU(),FoldLinear(96,96))
        self.register_buffer("knots",torch.zeros(FOLDS,2,BINS,2))

    def forward(self,x):
        n,a=x.shape[:2]
        h=self.block(x.flatten(0,1)[None].expand(FOLDS,-1,-1)).view(FOLDS,n,a,96)
        if self.related:
            # Signed -1, +1/2, +1, +2 are consecutive rows of each direction.
            c=h.reshape(FOLDS,n,5,4,96)
            neg,half,one,two=c.unbind(3)
            path=torch.cat((one-neg,two-one,one-half,two-3*one+2*half),-1)
            delta=self.curve(path.flatten(1,2)).view(FOLDS,n,5,1,96)
            h=(c+delta).reshape(FOLDS,n,a,96)
        summary=h.mean(2,True).expand_as(h)
        out=self.read(torch.cat((h,summary),-1).flatten(1,2)).view(FOLDS,n,a,4)
        if self.factor:
            # Common mismatch for the frozen prior; conditional repair and harm.
            out=torch.cat((out[:,:,:,:1].mean(2,True).expand(-1,-1,a,-1),out[:,:,:,1:]),-1)
        return out


def probabilities(raw,factor):
    adjust=math.log(BOOST)
    if factor:
        need=raw[...,0].sigmoid()
        return need*(raw[...,1]-adjust).sigmoid(),(1-need)*(raw[...,2]-adjust).sigmoid()
    p=(raw[...,:3]-raw.new_tensor([0.,adjust,adjust])).softmax(-1)
    return p[...,1],p[...,2]


def objective(raw,t,prior,rx,cfg):
    event=t[:,:,0].long()
    fix=(event==1).float()
    harm=(event==2).float()
    margin=t[:,:,1]
    if cfg["factor"]:
        off=(~prior).float()[None,:,None].expand_as(raw[...,0])
        prior_cost=F.binary_cross_entropy_with_logits(raw[...,0],off,reduction="none")
        target=(fix+harm)[None].expand_as(off)
        logit=torch.where(off.bool(),raw[...,1],raw[...,2])
        event_cost=F.binary_cross_entropy_with_logits(logit,target,reduction="none",
                                                      pos_weight=raw.new_tensor(BOOST))
        ce=event_cost+prior_cost
        # The auxiliary contrast uses the amplified probabilities, as in AVP12.
        need=raw[...,0].sigmoid()
        signal=need*raw[...,1].sigmoid()-(1-need)*raw[...,2].sigmoid()
    else:
        ce=-raw[...,:3].log_softmax(-1).gather(-1,event[None,:,:,None].expand(FOLDS,-1,-1,1)).squeeze(-1)
        ce=ce*torch.where(event==0,1.,BOOST)
        p=raw[...,:3].softmax(-1)
        signal=p[...,1]-p[...,2]
    mask=(torch.arange(FOLDS,device=rx.device)[:,None]!=rx[None]).float()
    signed=fix-harm
    delta=raw[...,3].tanh()-margin[None]
    cost=ce+delta.square()
    main=(cost.mean(2)*mask).sum(1)/mask.sum(1).clamp_min(1)
    a,b=slice(0,24),slice(24,48)
    matched=mask[:,a]*mask[:,b]
    error=signal-signed[None]
    pair=(delta[:,a]-delta[:,b]).square()+(error[:,a]-error[:,b]).square()
    twin=(pair.mean(2)*matched).sum(1)/matched.sum(1).clamp_min(1)
    rank=main.new_zeros(FOLDS)
    if cfg["ranking"]:
        # Only a measured difference between the two actions supplies an order.
        def gaps(q):
            v=q.unflatten(-1,(5,4))
            return torch.cat((v[...,1:]-v[...,:1],v[...,2:]-v[...,1:3]),-1)
        order=gaps(signed).sign()[None]
        decided=(order!=0)*mask[:,:,None,None]
        penalty=F.softplus(-order*gaps(signal)*4.)
        rank=(penalty*decided).sum((1,2,3))/decided.sum((1,2,3)).clamp_min(1)
    loss=main+.5*twin+.2*rank
    return loss.sum(),torch.stack((main.mean(),twin.mean(),rank.mean())).detach()


def fit_curve(score,outcome):
    """Fit a monotone piecewise-linear curve from sign-specific winner outcomes."""
    if score.ndim!=1 or score.numel()<BINS:
        raise ValueError("Insufficient calibration records")
    order=score.argsort()
    x=torch.stack([t.mean() for t in score[order].tensor_split(BINS)])
    y=torch.stack([t.mean() for t in outcome[order].tensor_split(BINS)])
    # Half weight on the initial expectation and half on the observed net change.
    cells=[]
    for i,value in enumerate(((x+y)*.5).tolist()):
        cells.append([i,i+1,value,1])
        while len(cells)>=2 and cells[-2][2]>=cells[-1][2]:
            _,end,v,n=cells.pop()
            begin,_,u,m=cells.pop()
            cells.append([begin,end,(u*m+v*n)/(m+n),m+n])
    values=x.clone()
    for begin,end,level,_ in cells:
        values[begin:end]=level
    return torch.stack((x,values),1)


def calibrator(scores,outcome):
    """One correction per packet and sign, avoiding twenty correlated copies."""
    family=torch.arange(ACTIONS,device=scores.device)%4
    result=[]
    for use in (family!=0,family==0):
        best,index=scores[:,use].max(1)
        actual=outcome[:,use].gather(1,index[:,None]).flatten()
        result.append(fit_curve(best,actual))
    return torch.stack(result)


def adjust(scores,knots):
    # scores: folds x batch x actions. Knots are fit before a deployment query.
    if scores.size(0)!=knots.size(0):
        raise ValueError("Wrong calibration fold")
    reverse=(torch.arange(ACTIONS,device=scores.device)%4==0).long()
    table=knots[:,reverse]
    x,y=table.unbind(-1)
    v=scores.transpose(1,2).contiguous()
    idx=torch.searchsorted(x.contiguous(),v).clamp(1,BINS-1)
    x0,x1=x.gather(2,idx-1),x.gather(2,idx)
    y0,y1=y.gather(2,idx-1),y.gather(2,idx)
    w=((v-x0)/(x1-x0).clamp_min(1.e-12)).clamp(0.,1.)
    calibrated=y0+(y1-y0)*w+(v-x1).relu()-(x0-v).relu()
    return calibrated.transpose(1,2).clamp(-1.,1.)


def decision(scores,guard):
    # A zero option is present even if the two signs disagree.
    lower=scores.mean(0)-scores.std(0,unbiased=False)
    index=F.pad(lower,(1,0)).argmax(1)
    selected=F.one_hot(index,ACTIONS+1)[:,1:].to(scores)
    if not guard:
        return selected
    choice=(selected*scores).sum(2)
    opposite=(torch.arange(ACTIONS,device=scores.device)[None]%4==0)!=((index-1)[:,None]%4==0)
    rival=scores.masked_fill(~opposite[None],-torch.inf).amax(2).clamp_min(0)
    diff=choice-rival
    return selected*((diff.mean(0)-diff.std(0,unbiased=False))>0)[:,None]


def choose(key,z,moves,scores):
    cfg=config(key)
    sel=decision(scores[int(cfg["calibrate"])],cfg["sign_guard"])
    return z+(sel[:,:,None]*moves).sum(1),sel


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.library=Proposals(n)
        self.head=Risk(key)

    def proposals(self,y):
        return self.score_proposals(*self.library(y))

    def score_proposals(self,z,moves,features):
        fix,harm=probabilities(self.head(features),self.head.factor)
        scores=fix-harm
        return z,moves,torch.stack((scores,adjust(scores,self.head.knots)))

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

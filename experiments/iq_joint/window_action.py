"""Direct correction actions on frozen complex branches, with an optional novel direction."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import packet_diversity as pdv
from complex_wave import Synthesizer,native_inputs,rms
from direct_paired import project
from peak_margin import statistics,tiles
from panel import WINDOW_ACTION_ARMS as ARMS

RULES=("plain","split","joint","weighted","paired","novel","guard","peak")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+N]


def origin(key):
    return "CPK"+str(ARMS.index(first(key)))


def config(key):
    i=ARMS.index(key)%N
    return dict(rule=RULES[i],teacher="none" if not i else "split" if i==1 else "joint",
                weighted=i>=3,paired_delta=i>=4,novel=i>=5,protect=i>=6,peak=i==7)


def gain_edit(a,d,w):
    interp=F.interpolate(w-.5,size=a.size(1),mode="linear",align_corners=False)
    return .5*d.sum(1)+project(a,(d*interp).sum(1,keepdim=True))[:,0]


def independent(a,d,v):
    # Remove the local real two-column span with a small ridge, then protect the global modes.
    scale=rms(a)
    x,y=tiles(d[:,0]/scale),tiles(d[:,1]/scale)
    z=tiles(v/scale)
    def dot(p,q):
        return (p*q.conj()).real.mean(-1,keepdim=True)
    xx,yy,xy=dot(x,x),dot(y,y),dot(x,y)
    ridge=1.e-4*(xx+yy)+1.e-10
    xx,yy=xx+ridge,yy+ridge
    det=xx*yy-xy.square()
    px,py=dot(x,z),dot(y,z)
    rem=z-x*((px*yy-py*xy)/det)-y*((py*xx-px*xy)/det)
    return project(a,rem.flatten(1)[:,None]*scale[:,None])[:,0]


class Actions(nn.Module):
    def __init__(self):
        super().__init__()
        self.global_code=nn.Sequential(nn.LayerNorm(352),nn.Linear(352,64),nn.SiLU())
        self.temporal=nn.Sequential(nn.Linear(60,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,64))
        self.stable=nn.Linear(128,2)
        self.detail=nn.Sequential(nn.Conv1d(128,96,3,padding=1),nn.SiLU(),nn.Conv1d(96,2,1))
        for layer in (self.stable,self.detail[-1]):
            nn.init.zeros_(layer.weight)
            nn.init.zeros_(layer.bias)
        self.extra=None

    def add_direction(self):
        self.extra=nn.Sequential(nn.Conv1d(16,24,5,padding=2),nn.SiLU(),
                                 nn.Conv1d(24,24,5,padding=4,dilation=2,groups=6),
                                 nn.SiLU(),nn.Conv1d(24,12,1))
        nn.init.zeros_(self.extra[-1].weight)
        nn.init.zeros_(self.extra[-1].bias)

    def forward(self,a,d,features):
        context,local,signals,basis=features
        global_code=self.global_code(context)
        detail=self.temporal(local)
        stable=self.stable(torch.cat((global_code,detail.mean(1)),1))
        x=torch.cat((global_code[:,None].expand(-1,16,-1),detail),2)
        adj=self.detail(x.transpose(1,2))
        w=.5+torch.tanh(stable[:,:,None]+adj-adj.mean(2,True))
        base=gain_edit(a,d,w)
        if self.extra is None:
            return base,w,torch.zeros_like(base)
        re,im=self.extra(signals).chunk(2,1)
        v=(torch.complex(re,im)*basis).sum(1)*(.01*rms(a))
        fresh=independent(a,d,v)
        return base+fresh,w,fresh


class Recovery(nn.Module):
    def __init__(self,key,n,source=None):
        super().__init__()
        self.key=key
        if source is None:
            self.parent=pdv.Recovery("PDV4",n)
            self.field=Synthesizer()
            self.field.guard=nn.Identity()
        else:
            self.parent=source.parent
            self.field=source.editor.field
        self.parent.eval().requires_grad_(False)
        self.field.eval().requires_grad_(False)
        base=Actions()
        extended=copy.deepcopy(base)
        extended.add_direction()
        self.heads=nn.ModuleList([copy.deepcopy(base if i<5 else extended) for i in range(N)])

    @torch.no_grad()
    def inputs(self,y,a):
        d,context,_,_,level=self.field(y,a)
        d=project(a,d)
        _,_,signals,basis=native_inputs(y,a)
        local=statistics(y,a,d,context,level)[:,:,352:]
        centered=local-local.mean(1,True)
        normalized=centered/(centered.square().mean(1,True)+1.e-5).sqrt()
        parts=signals.reshape(len(y),16,16,-1)
        local=torch.cat((local,normalized,parts.mean(3).transpose(1,2),
                         parts.std(3,unbiased=False).transpose(1,2)),2)
        return d,(context,local,signals,basis)

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        output=[head(a,d,x) for head in self.heads]
        return a,torch.stack([a+v[0] for v in output],1),torch.stack([v[1] for v in output],1)

    @torch.no_grad()
    def forward(self,y):
        a=self.parent(y)
        d,x=self.inputs(y,a)
        return a+self.heads[ARMS.index(self.key)%N](a,d,x)[0]


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    return waves[:,ARMS.index(key)%N],select(key,weights)[:,None].float()

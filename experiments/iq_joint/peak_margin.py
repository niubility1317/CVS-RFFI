"""Blind recovery with two continuous rank-eight readouts and six fixed controls."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import packet_diversity as pdv
from complex_wave import Synthesizer,rms
from direct_paired import project
from panel import PEAK_MARGIN_ARMS as ARMS

RULES=("channel","local","sum","half","local_half","local_quarter","rank","supervised_rank")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+N]


def config(key):
    i=ARMS.index(key)//N
    return dict(pair_cost=i>=1,reliable=i>=2,peak="protect" if i==3 else "signed" if i>=4 else "off",
                complement=i>=5,replay="uniform" if i==6 else "hard" if i==7 else "off")


def tiles(x):
    return x.reshape(len(x),16,-1)


def statistics(y,a,edits,context,level):
    """No training reference, source cohort, other packet, or receiver identifier."""
    base=a/rms(a)
    raw=y/rms(y)
    left,right=edits.unbind(1)
    def segment(t):
        return tiles(t).mean(-1)
    def dot(x,z):
        v=segment(x*z.conj())/(segment(x.abs().square())*segment(z.abs().square())+1.e-9).sqrt()
        return v.real,v.imag
    l,r=left/rms(a),right/rms(a)
    energy=[segment(t.abs().square()).log1p() for t in (base,raw,base-raw,100*l,100*r)]
    local=torch.stack((*energy,*dot(l,r),*dot(l,base),*dot(r,base),*dot(raw,base),level),-1)
    return torch.cat((context[:,None].expand(-1,16,-1),local),-1)


class Gain(nn.Module):
    def __init__(self):
        super().__init__()
        self.trunk=nn.Sequential(nn.Linear(352+14,96),nn.LayerNorm(96),nn.SiLU(),nn.Linear(96,8))
        self.up=nn.Linear(8,2)
        nn.init.zeros_(self.up.weight)
        nn.init.zeros_(self.up.bias)

    def forward(self,x,a,edits):
        code=self.trunk(x)
        weights=self.up(code).tanh().transpose(1,2)
        interp=F.interpolate(weights,size=a.size(1),mode="linear",align_corners=False)
        extra=project(a,(edits*interp).sum(1,keepdim=True))[:,0]
        return .5*edits.sum(1)+extra,code,weights+.5


class Editor(nn.Module):
    def __init__(self):
        super().__init__()
        self.field=Synthesizer()
        self.field.guard=nn.Identity()
        gain=Gain()
        self.gains=nn.ModuleList((gain,copy.deepcopy(gain)))

    def edits(self,y,a):
        d,context,_,_,level=self.field(y,a)
        return project(a,d),context,level

    def options(self,y,a):
        d,context,level=self.edits(y,a)
        x=statistics(y,a,d,context,level)
        (g,_,gw),(h,_,hw)=[head(x,a,d) for head in self.gains]
        l,r=d.unbind(1)
        waves=torch.stack((a+l,a+r,a+l+r,a+.5*(l+r),a+.5*r,a+.25*r,a+g,a+h),1)
        return waves,torch.stack((gw,hw),1)


def select(key,weights):
    return torch.full((len(weights),),ARMS.index(key)%N+1,device=weights.device,dtype=torch.long)


def choose(key,a,waves,weights):
    idx=ARMS.index(key)%N
    return waves[:,idx],select(key,weights)[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.key=key
        self.parent=pdv.Recovery("PDV4",n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=Editor()

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        return a,*self.editor.options(y,a)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

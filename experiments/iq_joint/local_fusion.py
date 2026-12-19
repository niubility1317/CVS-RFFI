"""Adaptive overlap-add fusion, with independent source-only utility controls."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
import packet_diversity as pdv
from complex_wave import Synthesizer,analysis,synthesize,rms
from direct_paired import BINS,N,Selector,project,expected,summary_features
from panel import LOCAL_FUSION_ARMS as ARMS

RULES=("channel","local","sum","fusion","mixed","no_clean_cal","no_clean_fit","event")
LAYERS=("margin","margin","sequence","pa","joint","sequence_pa","sequence_pa","sequence_pa")


def first(key):
    return ARMS[ARMS.index(key)//8*8]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+8]


def config(key):
    i=ARMS.index(key)//8
    return dict(layers=LAYERS[i],adaptive=i!=0,paired_delta=i>=6,complement=i==7)


class LocalField(Synthesizer):
    def __init__(self):
        super().__init__()
        self.guard=nn.Identity()
        # Zero initialization gives exactly the half-amplitude starting rule.
        self.blend=nn.Sequential(nn.Conv2d(12,16,1),nn.SiLU(),
                                 nn.Conv2d(16,16,3,padding=1,groups=4),nn.SiLU(),
                                 nn.Conv2d(16,2,1))
        nn.init.zeros_(self.blend[-1].weight)
        nn.init.zeros_(self.blend[-1].bias)

    def fuse(self,y,a,d,level,adaptive):
        if not adaptive:
            return .5*d.sum(1)
        scale=rms(a)
        anchor=analysis(a/scale,self.window)
        observed=analysis(y/rms(y),self.window)
        left,right=[analysis(v/scale,self.window) for v in d.unbind(1)]
        def relation(x,z):
            prod=x*z.conj()/(x.abs()*z.abs()+.001)
            return prod.real,prod.imag
        noise=F.interpolate(level[:,None],size=anchor.size(1),mode="linear",align_corners=False)
        inputs=torch.stack((anchor.abs().log1p(),observed.abs().log1p(),
                            (100*left.abs()).log1p(),(100*right.abs()).log1p(),
                            *relation(anchor,left),*relation(anchor,right),*relation(left*10,right*10),
                            relation(anchor,observed)[0],noise.transpose(1,2).expand_as(anchor.real)),1)
        p,q=self.blend(inputs).tanh().unbind(1)
        correction=synthesize(p*left+q*right,self.window)*scale
        # Reapply protection because time-frequency modulation can reintroduce protected modes.
        return .5*d.sum(1)+project(a,correction[:,None])[:,0]


class Calibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("cuts",torch.zeros(N,BINS-1))
        self.register_buffer("utility",torch.zeros(N,BINS))
        self.register_buffer("lower",torch.zeros(N,BINS))

    lookup=Selector.lookup


class Editor(nn.Module):
    def __init__(self,adaptive):
        super().__init__()
        self.adaptive=adaptive
        self.field=LocalField()
        if not adaptive:
            self.field.blend.requires_grad_(False)
        base=Selector()
        self.heads=nn.ModuleList([base,copy.deepcopy(base),copy.deepcopy(base)])
        self.split=Calibration()

    def edits(self,y,a):
        d,context,_,_,level=self.field(y,a)
        d=project(a,d)
        return d,self.field.fuse(y,a,d,level,self.adaptive),context,level

    def observe(self,y,a):
        d,fused,context,level=self.edits(y,a)
        left,right=d.unbind(1)
        waves=torch.stack((a+left,a+right,a+left+right,a+fused,y),1)
        return waves,summary_features(a,waves,context,level)

    def values(self,features):
        mixed,dirty,event=self.heads
        score=expected(mixed(features))
        return torch.stack((mixed.lookup(score)[1],self.split.lookup(score)[1],
                            dirty.lookup(expected(dirty(features)))[1],
                            event.lookup(expected(event(features)))[1]),2)


def select(key,values):
    index=ARMS.index(key)%8
    if index<4:
        return torch.full((len(values),),index+1,device=values.device,dtype=torch.long)
    score,idx=values[:,:,index-4].max(1)
    return torch.where(score>0,idx+1,0)


def choose(key,a,waves,values):
    idx=select(key,values)
    selected=waves[torch.arange(len(a),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,selected,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.key=key
        self.parent=pdv.Recovery("PDV4",n) if parent is None else parent
        self.parent.eval().requires_grad_(False)
        self.editor=Editor(config(key)["adaptive"])

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        waves,features=self.editor.observe(y,a)
        return a,waves,self.editor.values(features)

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

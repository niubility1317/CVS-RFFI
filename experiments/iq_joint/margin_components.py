"""Single-IQ continuous correction with two separately valued edits and their interaction."""
import torch
from torch import nn
from torch.nn import functional as F
import complex_wave as wave
import packet_diversity as pdv
from detail_residual import rms
from panel import MARGIN_COMPONENT_ARMS as ARMS

RULES=("spectral","local","sum","common","separate")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+N]


def config(key):
    g,j=divmod(ARMS.index(key),N)
    return dict(directional=g>=1,layerwise=g>=2,uncertain=g>=3,observation=g>=4,
                paired_response=g>=5,rule=RULES[j])


def blocks(z):
    return F.adaptive_avg_pool1d(z,16)


class Editor(wave.Synthesizer):
    def __init__(self,observation):
        super().__init__()
        self.guard=nn.Sequential(nn.Linear(352,160),nn.SiLU(),nn.Linear(160,96))
        # No shared gradient from the action heads into either waveform branch.
        self.value=nn.Sequential(nn.Linear(96+8*16,128),nn.SiLU(),nn.Linear(128,9))
        if observation:
            self.return_path=nn.Sequential(nn.Conv1d(4,16,7,padding=3),nn.SiLU(),nn.Conv1d(16,2,1))
            nn.init.zeros_(self.return_path[-1].weight)
            nn.init.zeros_(self.return_path[-1].bias)
        else:
            self.return_path=None

    def components(self,y,a):
        edits,embedding,stable,instant,level=super().forward(y,a)
        u,d,_,_=wave.native_inputs(y,a)
        scale=rms(a)
        cross=d*u.conj()
        if self.return_path is not None:
            observed=torch.stack((u.abs(),d.abs(),cross.real,cross.imag),1)
            gain=wave.complex_conv(self.return_path(observed))[:,0]
            return_edit=.05*scale*wave.orthogonal(d*gain,u)
            edits=torch.stack((edits[:,0],edits[:,1]+return_edit),1)
        with torch.no_grad():
            e,f=(edits/scale[:,None]).unbind(1)
            stats=blocks(torch.stack((d.abs(),cross.real,cross.imag,25*e.abs(),25*f.abs(),
                        25*(e*d.conj()).real,25*(f*d.conj()).real),1))
            features=torch.cat((stats,level[:,None]),1).flatten(1)
        return edits,torch.cat((embedding,features),1),stable,instant,level

    def forward(self,y,a):
        edits,inputs,stable,instant,level=self.components(y,a)
        scores=self.value(inputs).reshape(len(a),3,3)
        return edits,scores,stable,instant,level


def coefficients(scores):
    _,win,loss=scores.softmax(-1).unbind(-1)
    signed=win-loss
    mass=win+loss
    # Half of the excess joint value is assigned to each branch. This is the
    # two-player Shapley sum with the unchanged packet worth zero.
    interaction=signed[:,2:]-signed[:,:2].sum(1,keepdim=True)
    marginal=signed[:,:2]+.5*interaction
    separate=marginal/(mass[:,:2]+.5*interaction.abs()+.005)
    common=signed[:,2:]/(mass[:,2:]+.005)
    return torch.cat((common,separate),1).clamp(0.,1.)


def proposals(a,edits,scores):
    weights=coefficients(scores)
    total=edits.sum(1,keepdim=True)
    common=total*weights[:,:1,None]
    separate=(edits*weights[:,1:,None]).sum(1,keepdim=True)
    return a,torch.cat((edits,total,common,separate),1),weights


def select(key,weights):
    mode=ARMS.index(key)%N+1
    code=torch.full((len(weights),),mode,dtype=torch.long,device=weights.device)
    if mode<=3:
        return code
    active=weights[:,0]>0 if mode==4 else (weights[:,1:]>0).any(1)
    return torch.where(active,code,0)


def choose(key,a,edits,weights):
    idx=select(key,weights)
    delta=edits[torch.arange(len(idx),device=a.device),(idx-1).clamp_min(0)]
    return torch.where(idx[:,None]>0,a+delta,a),idx[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n):
        super().__init__()
        self.key=key
        self.parent=pdv.Recovery("PDV4",n)
        self.editor=Editor(config(key)["observation"])

    @torch.no_grad()
    def proposals(self,y):
        a=self.parent(y)
        return proposals(a,*self.editor(y,a)[:2])

    def forward(self,y):
        return choose(self.key,*self.proposals(y))[0]

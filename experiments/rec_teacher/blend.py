"""PAGR frequency-local mixing of four physically constrained increments.

The learned operators never see V, a capture identity or another test packet.
"""
import torch
from torch import nn
from torch.nn import functional as F

from common import (BASE, BLEND, BATCHES, CYCLE, FIELD_RUN, N, RUN, SIDE,
                    STACK_ARMS, check, read, reader_api)
from consensus import limit, real_gain
from inherited import PARENTS, rms
from physics_bank import corrections
from stacked import Portfolio as Bank, fold_edits

ARMS=STACK_ARMS
ROOT=BASE/SIDE
WIDTH=64
A=5+len(ARMS)
ACTIONS=("PGT2","raw","half","real","PEER",*ARMS)


def inputs(parts,peer):
    """Preserve PGT2 coordinates. Form bounded radial and remaining complex directions."""
    _,_,obs,tc,_,z=parts
    cg,_,repeat,_=corrections(parts,peer)
    scale=rms(z)
    directions=torch.stack((peer,cg-z,repeat-z,limit(tc-z,scale,.08)),1)
    spec=torch.fft.fft(z,norm="ortho")
    d=torch.fft.fft(directions,norm="ortho")
    level=spec.abs().square()
    ratio=d*spec[:,None].conj()/(level[:,None]+.004*scale[:,None].square())
    radial=ratio.real.clamp(-.35,.35)
    residue=d-radial*spec[:,None]
    obs_power=torch.fft.fft(obs,norm="ortho").abs().square()
    x=torch.cat((torch.log1p(level/scale.square())[:,None],
                 torch.log1p(obs_power/scale.square())[:,None],
                 ratio.real.asinh(),ratio.imag.asinh(),
                 torch.log1p(d.abs()/scale[:,None])),1)
    # Bands contain 4 (WiSig) or 32 (LoRa) adjacent bins.
    block=4 if z.shape[1]==256 else 32
    feat=F.avg_pool1d(x,block,block)
    return z,scale,spec,radial,residue,feat


class Layer(nn.Module):
    def __init__(self,dilation):
        super().__init__()
        self.body=nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),
             nn.Conv1d(WIDTH,WIDTH,3,padding=dilation,dilation=dilation,padding_mode="circular"),
             nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,WIDTH,1))

    def forward(self,x):
        return x+self.body(x)


class Mixer(nn.Module):
    def __init__(self,arm):
        super().__init__()
        check(BLEND and arm in ARMS,"unknown mixer")
        self.arm=arm
        self.features=nn.Sequential(nn.Conv1d(14,WIDTH,1),*[Layer(d) for d in (1,2,4,8,2,1)])
        self.readout=nn.Conv1d(WIDTH,8,1)
        nn.init.zeros_(self.readout.weight)
        nn.init.zeros_(self.readout.bias)

    def forward(self,data):
        z,scale,spec,radial,residue,x=data
        score=self.readout(self.features(x))
        if self.arm=="PACKET":
            score=score.mean(-1,keepdim=True)
        coeff=F.interpolate(score.tanh(),size=spec.size(-1),mode="nearest")
        gain=(coeff[:,:4]*radial).sum(1).clamp(-.35,.35)
        change=gain*spec
        if self.arm!="REAL":
            change=change+(coeff[:,4:]*residue).sum(1)
        increment=torch.fft.ifft(change,norm="ortho")
        return z+limit(increment,scale,.085)


class Portfolio(Bank):
    def __init__(self,api,nets,source=False):
        super().__init__(api,use_reader=False,source=source)
        self.nets=nets

    def bank(self,y,rx=None):
        parts,_=self.parts(y)
        delta=self.update(parts) if rx is None else fold_edits(self.folds,parts,rx,40)
        z=parts[-1]
        data=inputs(parts,delta)
        return torch.stack((z,y,z+.5*delta,z+real_gain(z,delta),z+delta,
                            *(g(data) for g in self.nets.values())),1),z,None

    @torch.no_grad()
    def __call__(self,y):
        return self.bank(y)

    @torch.no_grad()
    def heldout(self,y,rx):
        return self.bank(y,rx)

    @torch.no_grad()
    def single(self,arm,y):
        check(arm in self.nets and y.ndim==2 and y.size(1)==N[SIDE] and
              y.dtype==torch.complex64,"wrong arm, type or aperture")
        parts,_=self.parts(y)
        return self.nets[arm](inputs(parts,self.update(parts)))


def outputs():
    return {a:(lambda x,p,j=i:torch.full((len(x),),j,dtype=torch.long,device=x.device))
            for i,a in enumerate(ARMS,5)}


def check_mixer(arm,state,frozen):
    c=frozen["source"]
    expected=(RUN,SIDE,arm,CYCLE,FIELD_RUN,str(PARENTS[SIDE]/"final.pt"),6*BATCHES[SIDE])
    check((state["run"],state["side"],state["arm"],state["cycle"],state["field_run"],
           state["parent"],state["step"])==expected and tuple(state["actions"])==ACTIONS and
          (c["run"],c["side"],c["arm"],c["cycle"],c["field_run"],c["parent"],frozen["step"])==expected
          and c["query_reads"]==c["u_tx_reads"]==frozen["query_reads"]==0,"invalid mixer lineage")


def load(api,arms=ARMS,source=False):
    nets={}
    for arm in arms:
        state=torch.load(ROOT/arm/"teacher.pt",map_location="cpu",weights_only=True)
        check_mixer(arm,state,read(ROOT/arm/"frozen.json"))
        net=Mixer(arm)
        net.load_state_dict(state["mixer"],strict=True)
        nets[arm]=net.cuda().eval().requires_grad_(False)
    return Portfolio(api,nets,source=source)


def deploy(arm):
    port=load(reader_api(SIDE),(arm,))
    return lambda y:port.single(arm,y)

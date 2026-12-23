"""Estimate repeatable and noise-dependent errors in a frozen restorer's output frame."""
import torch
from torch import nn
from torch.nn import functional as F
from band_repair import rms, align
from cycle_field import PERIOD, WIDTH, CycleBlock, parts
from iq_inverse import delay
from ramp_field import match
from panel import NOISE_BIAS_ARMS as KEYS

PARENT = "BTL1"
CONFIG = {KEYS[0]:"cross_draw",KEYS[1]:"pre_noise"}
FIELDS = ("loss","repeat","offset","sum","clean","soft","random_rms","bias_rms","grad")


def group_keys(g):
    if g!=0:
        raise ValueError("Unknown output group")
    return KEYS


def centered(v,u,limit):
    v = v-u*(v*u.conj()).mean(1,True)
    return v*(limit/rms(v)).clamp_max(1.)


class Decompose(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.period = PERIOD[n]
        self.input = nn.Conv1d(80,WIDTH,1)
        self.layers = nn.ModuleList(CycleBlock(i) for i in (1,2,4,8,2,1))
        self.output = nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,16,1))
        nn.init.zeros_(self.output[-1].weight)
        nn.init.zeros_(self.output[-1].bias)

    def forward(self,data):
        y,obs,tc,anchor,z = data
        scale = rms(z)
        u,raw = z/scale,y/rms(y)
        unit = u/(u.abs()+.04)
        stack = torch.stack((u,align(raw,u),align(delay(raw,-24),u),
            (obs-z)/scale,(tc-obs)/scale,(anchor-tc)/scale,(z-anchor)/scale,
            delay(u,self.period),delay(u,-self.period),delay(u,1)-delay(u,-1)),1)
        fea = torch.view_as_real(stack*unit[:,None].conj()).movedim(-1,2)
        h = self.input(fea.reshape(len(z),20,-1,4).transpose(2,3).reshape(len(z),80,-1))
        for layer in self.layers:
            h = layer(h,self.period//4)
        v = self.output(h).reshape(len(z),4,4,-1).transpose(2,3).reshape(len(z),4,-1)
        a = centered(.05*unit*torch.complex(v[:,0],v[:,1]),u,.12)
        b = centered(.05*unit*torch.complex(v[:,2],v[:,3]),u,.12)
        return a,b


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.mode = CONFIG[key]
        self.field = Decompose(n)

    def estimates(self,data):
        z = data[-1]
        a,b = self.field(data)
        return {"cross_draw":z+rms(z)*a,"pre_noise":z+rms(z)*centered(a+b,z/rms(z),.12)}

    def forward(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=self.n:
            raise ValueError("Expected a batch of native IQ")
        return self.estimates(parts(self.backbone,y))[self.mode]


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    out = net.estimates(parts(net.backbone,y))
    return {k:out[m.mode] for k,m in models.items()}


def other_draw(z):
    if len(z)!=52:
        raise ValueError("Expected two noise realizations of 24 pairs and 4 clean")
    return torch.cat((z[24:48],z[:24],z[-4:]))


@torch.no_grad()
def references(z,source):
    # Both references are expressed in the frame of the current observation.
    u = z/rms(z)
    def delta(t):
        return centered(match(t/rms(t),u,t)-u,u,.30)
    return delta(other_draw(z)),delta(source)


def objective(net,data,source,soft_target,reader):
    z = data[-1]
    a,b = net.field(data)
    same,goal = references(z,source)
    def power(v):
        return v.abs().square().mean(1)
    # Predict the other draw, then the additional correction to the noise-free
    # observation's BTL1 output. Each term is conditional on this draw only.
    repeat = power(a-same).mean()
    offset = power(b-(goal-same)).mean()
    total = centered(a+b,z/rms(z),.12)
    joint = power(total-goal).mean()
    clean = (power(a)+power(b))[-4:].mean()
    scores = reader(z+rms(z)*total)
    soft = F.kl_div((scores/2).log_softmax(1),(soft_target/2).softmax(1),
                    reduction="batchmean")*4
    loss = repeat+offset+joint+4*clean+.05*soft
    return loss,torch.stack((loss,repeat,offset,joint,clean,soft,
                             rms(a).mean(),rms(b).mean())).detach()

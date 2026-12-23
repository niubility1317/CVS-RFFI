"""Noise-only front end on the native observation, before a frozen BTL1."""
import torch
from torch import nn
from torch.nn import functional as F
from band_repair import rms
from cycle_field import PERIOD, CycleBlock, WIDTH
from iq_inverse import delay
from panel import PAIRED_FRONT_ARMS as KEYS

PARENT = "BTL1"
CONFIG = dict(zip(KEYS,(.5,1.),strict=True))
FIELDS = ("total","error","twin","quiet","noise_scale","removed","grad")


def group_keys(g):
    if g!=0:
        raise ValueError("One shared denoiser fit")
    return KEYS


def local(x):
    return F.avg_pool1d(x,17,1,8,count_include_pad=False)


def evidence(u,period):
    # Estimate complex local alignment of four homologous neighborhoods.
    v = torch.stack([delay(u,i*period) for i in (-2,-1,1,2)],1)
    c = u[:,None]*v.conj()
    real,imag,power = local(torch.cat((c.real,c.imag,v.abs().square()),1)).chunk(3,1)
    echoes = v*torch.complex(real,imag)/(power+.025)
    around = torch.stack([delay(u,i) for i in (-2,-1,0,1,2)],1)
    carrier = u/(u.abs()+.04)
    stack = torch.cat((around,echoes,echoes.mean(1,keepdim=True)),1)
    data = torch.view_as_real(stack*carrier[:,None].conj()).movedim(-1,2)
    return data.reshape(len(u),20,-1,4).transpose(2,3).reshape(len(u),80,-1),carrier


class Cleaner(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.period = PERIOD[n]
        self.first = nn.Conv1d(80,WIDTH,1)
        self.layers = nn.ModuleList(CycleBlock(i) for i in (1,2,4,8,2,1))
        self.estimate = nn.Sequential(nn.GroupNorm(8,WIDTH),nn.SiLU(),nn.Conv1d(WIDTH,12,1))
        nn.init.normal_(self.estimate[-1].weight,std=.003)
        nn.init.zeros_(self.estimate[-1].bias)

    def forward(self,y):
        scale = rms(y)
        values,carrier = evidence(y/scale,self.period)
        state = self.first(values)
        for layer in self.layers:
            state = layer(state,self.period//4)
        out = self.estimate(state).reshape(len(y),3,4,-1).transpose(2,3).reshape(len(y),3,-1)
        sigma = (.2*out[:,2]-2.5).sigmoid()
        noise = scale*carrier*torch.complex(out[:,0],out[:,1])*sigma
        return noise,sigma


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.strength = CONFIG[key]
        self.cleaner = Cleaner(n)

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Wrong native IQ")
        noise,_ = self.cleaner(y)
        return self.backbone(y-self.strength*noise)


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    if any(k!=m.key for k,m in models.items()):
        raise ValueError("Mismatched denoising group")
    noise,_ = net.cleaner(y)
    return {k:net.backbone(y-m.strength*noise) for k,m in models.items()}


def objective(cleaner,y,signal,level,*,bias_weight=0.):
    # Last four records are unchanged clean controls. Each earlier pair has
    # the same underlying channel and physical transmission but independent noise.
    noise,sigma = cleaner(y)
    scale = rms(y)
    estimate = y-noise
    diff = (estimate-signal)/scale
    power = diff.abs().square().mean(-1)
    rel = level/scale
    norm = rel.flatten().square()+.001
    error = (power[:-4]/norm[:-4]).mean()
    a,b = estimate[:-4].chunk(2)
    denom = level[:-4].chunk(2)[0].square()+.001*rms(signal[:-4].chunk(2)[0]).square()
    twin = ((a-b).abs().square().mean(1,True)/(2*denom.clamp_min(1.e-9))).mean()
    quiet = power[-4:].mean()
    calibration = F.smooth_l1_loss((sigma.mean(1,True)+.005).log(),(rel+.005).log(),beta=.25)
    loss = error+.12*twin+80*quiet+.05*calibration
    record = (error,twin,quiet,calibration,(rms(noise)/scale).mean())
    if bias_weight:
        # Independent draws conditional on the same noiseless signal give an
        # unbiased inner-product estimate of squared conditional mean error.
        # A weight <1 keeps the combined per-pair quadratic nonnegative.
        a,b = (diff[:-4]/norm[:-4,None].sqrt()).chunk(2)
        bias = (a.conj()*b).real.mean()
        loss = loss+bias_weight*bias
        record = (*record,bias)
    return loss,torch.stack((loss,*record)).detach()

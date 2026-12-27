"""Frequency-local allocation of a frozen pre-restoration noise estimate."""
import torch
from torch import nn
from torch.nn import functional as F
from paired_front import Cleaner,rms
from panel import BAND_NOISE_ARMS as KEYS

PARENT = "BTL1"
DENOISER = "20261224-phase1-iq-biasfront-wisig-lora-m4-r01"
CONFIG = dict(zip(KEYS,((False,False),(True,False),(False,True),(True,True)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("One shared noise estimate")
    return KEYS


def local(t):
    h = max(2,t.size(1)//128)
    return F.avg_pool1d(F.pad(t[:,None],(h,h),mode="circular"),2*h+1,stride=1)[:,0]


def components(y,noise):
    if (y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1) not in (256,8192)
            or noise.shape!=y.shape):
        raise ValueError("Expected matched native IQ and noise")
    scale = rms(y)
    a = torch.fft.fft((y-noise)/scale,norm="ortho")
    n = torch.fft.fft(noise/scale,norm="ortho")
    power = local(a.abs().square())
    floor = local(n.abs().square())
    fraction = power/(power+floor+1.e-8)
    cross = n*a.conj()
    coherent = torch.complex(local(cross.real),local(cross.imag))/(power+1.e-6)
    return n,n-a*coherent,fraction,scale


def remove(parts,k):
    n,residual,fraction,scale = parts
    inside,protect = CONFIG[k]
    weight = fraction if inside else 1.-fraction
    return .5*scale*torch.fft.ifft(weight*(residual if protect else n),norm="ortho")


class Recovery(nn.Module):
    def __init__(self,key,backbone,n,cleaner=None):
        super().__init__()
        if key not in KEYS or n not in (256,8192):
            raise ValueError("Unknown spectral front")
        self.n,self.key,self.backbone = n,key,backbone
        self.cleaner = Cleaner(n) if cleaner is None else cleaner

    def forward(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=self.n:
            raise ValueError("Invalid native input")
        parts = components(y,self.cleaner(y)[0])
        return self.backbone(y-remove(parts,self.key))


@torch.no_grad()
def grouped(models,y):
    m = next(iter(models.values()))
    parts = components(y,m.cleaner(y)[0])
    return {k:m.backbone(y-remove(parts,k)) for k in models}

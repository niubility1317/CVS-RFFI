"""Fit relative carrier drift from source pairs solely for the training loss."""
import torch
import cycle_field as base
from cycle_field import PARENT, PLANS, FIELDS, grouped, parts, rms, align
from panel import RAMP_FIELD_ARMS as KEYS

CONFIG = dict(zip(KEYS,PLANS,strict=True))


def group_keys(g):
    if g not in (0,1):
        raise ValueError("Unknown ramp group")
    return KEYS[4*g:4*g+4]


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        super().__init__(base.KEYS[KEYS.index(key)],backbone,n)
        self.key = key


@torch.no_grad()
def reference_rotation(z,clean):
    # Estimate slope on the fixed parent, independently of the learned edit.
    if z.shape!=clean.shape or z.ndim!=2 or z.shape[1] not in base.PERIOD:
        raise ValueError("Invalid matched source pair")
    cross = clean*(z/rms(z)).conj()
    blocks = cross.reshape(len(z),-1,32).mean(-1)
    bins = 16*blocks.shape[1]
    spec = torch.fft.fft(blocks,n=bins).abs()
    peak = spec.argmax(1)
    b = torch.arange(len(z),device=z.device)
    left,mid,right = (spec[b,(peak+i)%bins] for i in (-1,0,1))
    # Quadratic sub-bin interpolation of the local magnitude maximum.
    offset = .5*(right-left)/(2*mid-left-right).clamp_min(1.e-8)
    freq = (torch.fft.fftfreq(bins,device=z.device)[peak]+offset.clamp(-.5,.5)/bins)/32
    angle = 2*torch.pi*freq[:,None]*torch.arange(z.size(1),device=z.device)
    return torch.polar(torch.ones_like(angle),angle)


def match(output,clean,z):
    # The rotation has no gradient. Gradients still pass through the waveform.
    return align(output*reference_rotation(z,clean),clean)


def objective(*args):
    return base.objective(*args,carrier_fit=match)

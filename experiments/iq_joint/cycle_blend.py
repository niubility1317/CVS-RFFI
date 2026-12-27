"""Single-packet coherence mixing of periodic and uncertainty-corrected estimates."""
import torch
from torch import nn
import cycle_field
import odd_probe
from odd_probe import PARENT,directions,SEED,rms,PERIOD
from panel import CYCLE_BLEND_ARMS as KEYS

CYCLE_RUN = "20261224-phase1-iq-rampfield-wisig-lora-m16-r01"
CONFIG = dict(zip(KEYS,((False,.5),(True,.5),(False,1.),(True,1.)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Expected a single joint source fit")
    return KEYS


def coherence(z):
    p = PERIOD[z.size(1)]
    n = z.size(1)//p
    x = z[:,:n*p].reshape(len(z),n,p)
    x = x/rms(x)
    if z.device.type=="cpu":
        gram = (x.unsqueeze(2)*x.conj().unsqueeze(1)).mean(3)
    else:
        gram = torch.bmm(x,x.mH)/p
    energy = gram.abs().square().clamp_max(1.)
    similarity = (energy.sum(2)-energy.diagonal(dim1=1,dim2=2))/(n-1)
    return similarity.clamp(0.,1.).prod(1,True)


def blend(key,z,repeat,noise,weight):
    adaptive,gain = CONFIG[key]
    w = weight if adaptive else torch.full_like(weight,.5)
    return z+w*gain*repeat+(1.-w)*(noise-z)


def measure(model,y):
    if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=model.n:
        raise ValueError("Expected native single-packet IQ")
    data = cycle_field.parts(model.backbone,y)
    z = data[-1]
    repeat = model.field(data)
    terms = odd_probe.probe(model.backbone,y,model.vectors,anchor=z)
    noise = odd_probe.evaluate(terms,("OPR3",))["OPR3"]
    return z,repeat,noise,coherence(z),terms[3]


class Recovery(nn.Module):
    def __init__(self,key,backbone,n,field=None):
        super().__init__()
        if key not in KEYS or n not in PERIOD:
            raise ValueError("Wrong phase or noise operator")
        self.key,self.n,self.backbone = key,n,backbone
        self.field = cycle_field.Field(n) if field is None else field
        self.register_buffer("vectors",directions(n))

    def forward(self,y):
        return blend(self.key,*measure(self,y)[:4])


@torch.no_grad()
def grouped(models,y):
    args = measure(next(iter(models.values())),y)
    return {k:blend(k,*args[:4]) for k in models}

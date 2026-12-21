"""Observation-domain SFX5 student. The entire deployment graph is independent of aperture."""
import copy
import torch
from torch import nn
from torch.nn import functional as F
from observable_run import Observable
from iq_inverse import Residual,gradient,delay
from panel import SFX5_OBSERVATION_ARMS as KEYS
import sfx5_mobile as m

# Large-scale correction width, intermediate distillation, paired margin protection.
CONFIG = dict(zip(KEYS,((64,False,False),(64,True,False),(64,True,True),(0,True,True)),strict=True))


class CompressedContext(nn.Module):
    def __init__(self,source,width):
        super().__init__()
        self.local,self.encode,self.decode = source.local,source.encode,source.decode
        self.width = width
        if width:
            self.slow = nn.Sequential(nn.Conv1d(96,width,8,4,2),
                                      *[Residual(width,d) for d in (1,4,16)])
            self.global_affine = nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(width,width,1),
                                               nn.SiLU(),nn.Conv1d(width,2*width,1))
            self.up = nn.ConvTranspose1d(width,96,8,4,2)
            nn.init.zeros_(self.up.weight)
            nn.init.zeros_(self.up.bias)

    def forward(self,x):
        h = self.encode(x)
        if self.width:
            h = h+coarse(self,h)
        return self.local(x)+self.decode(h)


def coarse(kernel,h):
    value = kernel.slow(h)
    a,c = kernel.global_affine(value).chunk(2,1)
    return kernel.up(value*(1+.5*a.tanh())+c)


class Observer(nn.Module):
    def __init__(self,key,source=None):
        super().__init__()
        width = CONFIG[key][0]
        self.base = Observable("O7") if source is None else copy.deepcopy(source)
        ctx = self.base.context
        ctx.kernel = CompressedContext(ctx.kernel,width)
        self.edit = nn.Sequential(nn.Linear(5*32+2,64),m.Mix(1),m.Mix(4),m.Mix(8),nn.LayerNorm(64))
        self.corrections = nn.Linear(64,3*32)
        nn.init.zeros_(self.corrections.weight)
        nn.init.zeros_(self.corrections.bias)

    def details(self,y):
        z,_,timing = self.base(y,aux=True)
        p = timing.softmax(1)
        scale = m.rms(z)
        obs = y/m.rms(y)
        shifted = obs+p[:,1:]*(delay(obs,-24)-obs)
        u = z/scale
        local = m.tokens(torch.stack((u,obs,shifted,shifted-u,gradient(u)),1))
        h = self.edit(torch.cat((local,p[:,None].expand(-1,local.size(1),-1)),2))
        strength = m.old.orientation(y,z.detach())[0]
        blend = torch.stack((1-strength,strength,torch.ones_like(strength)),1)
        edits = .045*scale[:,None]*blend*m.old.decode(self.corrections(h),3)
        return z+edits.sum(1),z,edits,h

    def forward(self,y):
        return self.details(y)[0]


def trainable(net,features):
    net.requires_grad_(False)
    kernel = net.base.context.kernel
    first = list(kernel.decode.requires_grad_(True).parameters())
    late = list(net.edit.requires_grad_(True).parameters())+list(net.corrections.requires_grad_(True).parameters())
    if kernel.width:
        for part in (kernel.slow,kernel.global_affine,kernel.up):
            late.extend(part.requires_grad_(True).parameters())
    aux = nn.Linear(64,128).to(first[0].device) if features else None
    if features:
        late.extend(aux.parameters())
    return first,late,aux


def objective(net,key,aux,batch,ref,transform,side,guided,teacher):
    width,features,protect = CONFIG[key]
    record,handles = {},[]
    if width and features:
        kernel = net.base.context.kernel
        def get_input(module,args,out):
            record["x"] = out.detach()
        def get_output(module,args,out):
            record["up"] = out
        handles = [kernel.encode.register_forward_hook(get_input),kernel.up.register_forward_hook(get_output)]
    try:
        base_key = "SMD2" if protect else "SMD1" if features else "SMD0"
        loss,log = m.loss(net,base_key,aux,batch,ref,transform,side,guided)
    finally:
        for handle in handles:
            handle.remove()
    hint = loss.new_zeros(())
    if width and features:
        with torch.no_grad():
            target = coarse(teacher,record["x"])
        hint = ((record["up"]-target).square().mean((1,2))/
                (target.square().mean((1,2))+.001)).mean()
        loss = loss+.01*hint
    return loss,torch.cat((loss.detach().view(1),log[1:],hint.detach().view(1)))

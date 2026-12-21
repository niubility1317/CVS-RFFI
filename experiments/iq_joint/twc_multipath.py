"""Small shared axial prior with a per-burst regularized multipath estimate."""
import copy

import torch
from torch import nn
from torch.nn import functional as F

from cycle_posterior import Axial, PERIOD
from observable_run import Observable
from sfx5_observation import CompressedContext
from iq_inverse import delay,gradient,iq
from sfx5_mobile import rms
from wave_consistency import coherent
import twc_periodic as previous
from panel import MULTIPATH_AXIAL_ARMS as KEYS


CONFIG = dict(zip(KEYS,(
    (kind,loss)
    for kind in ("mean","coherent","inverse","refine")
    for loss in ("signal","identity","robust")
),strict=True))
NAMES = previous.NAMES


@torch.no_grad()
def echo_features(x,measured,valid):
    """Fit a short complex channel around the direct path. No batch-level statistics."""
    n = x.size(1)
    basis = torch.stack([delay(x,d) for d in range(-2,15)],2)
    diff = measured-x
    obs = valid*diff
    system = basis.mH@(basis*valid[:,:,None])/n
    signal = (basis.conj()*obs[:,:,None]).mean(1)
    ridge = .025+.15*obs.abs().square().mean(1,True).clamp(0.,1.)
    diag = torch.eye(17,device=x.device,dtype=x.dtype)
    weights = torch.linalg.solve(system+ridge[:,:,None]*diag,signal.unsqueeze(-1)).squeeze(2)
    response = 1+torch.fft.fft(F.pad(weights,(0,n-17)).roll(-2,1))
    residual = valid*(diff-(basis*weights[:,None]).sum(2))
    floor = .02+residual.abs().square().mean(1,True).clamp(0.,2.)
    gradient_fft = torch.fft.fft(residual)*response.conj()
    correction = torch.fft.ifft(gradient_fft/(response.abs().square()+floor))
    adjoint = torch.fft.ifft(gradient_fft)
    return residual,adjoint,correction


class MultipathStudent(nn.Module):
    def __init__(self,key,source=None):
        super().__init__()
        self.kind = CONFIG[key][0]
        self.base = Observable("O7") if source is None else copy.deepcopy(source)
        self.base.context.kernel = CompressedContext(self.base.context.kernel,64)
        # Position 4 within a patch, then phase index, then complete or partial cycle.
        self.embed = nn.Conv2d(22*4,64,1)
        self.layers = nn.Sequential(Axial(64,True),Axial(64,False),nn.GroupNorm(8,64),nn.SiLU())
        self.read = nn.Conv2d(64,6*4,1)
        nn.init.zeros_(self.read.weight)
        nn.init.zeros_(self.read.bias)

    @torch.no_grad()
    def observe(self,y):
        z,_,logits,_ = self.base.parts(y,"context")
        return z,logits

    def details(self,y,initial,logit):
        n = y.size(1)
        period = PERIOD[n]
        padding = (-n)%period
        obs = self.base.context(y,initial,logit)
        scale = rms(obs)
        raw = y/rms(y)
        shift = logit.softmax(1)[:,1:]
        aligned = raw+shift*(delay(raw,-24)-raw)
        valid = 1-shift*(torch.arange(n,device=y.device)>=n-24).float()
        def match(v):
            if self.kind=="mean":
                return previous.consensus(v)
            return coherent(v,period)
        ref = match(aligned)
        z = obs
        count = 2 if self.kind=="refine" else 1
        edits = 0
        for _ in range(count):
            u = z/scale
            if self.kind in ("inverse","refine"):
                residual,adjoint,correction = echo_features(u,aligned,valid)
            else:
                residual = adjoint = correction = valid*(aligned-u)
            signals = [u,raw,aligned,aligned-u,gradient(u),ref,match(u)-u,
                       residual,adjoint,correction]
            x = torch.cat([iq(v) for v in signals]+[valid[:,None],shift[:,:,None].expand(-1,1,n)],1)
            x = F.pad(x,(0,padding)).reshape(len(y),22,-1,period//4,4)
            h = self.layers(self.embed(x.permute(0,1,4,2,3).flatten(1,2)))
            q = self.read(h).reshape(len(y),6,4,-1,period//4).permute(0,1,3,4,2)
            q = q.flatten(2)[:,:,:n]
            step = torch.complex(q[:,::2],q[:,1::2])
            z = z+(.09/count)*scale*step[:,0]
            edits = edits+(.035/count)*scale[:,None]*step[:,1:]
        h = h.flatten(2)[:,:,:n//4].transpose(1,2)
        return z+edits.sum(1),obs,z,edits,h

    def forward(self,y):
        return self.details(y,*self.observe(y))[0]


def groups(net):
    net.requires_grad_(False)
    kernel = net.base.context.kernel
    early = nn.ModuleList([kernel.local,kernel.encode,kernel.decode]).requires_grad_(True)
    late = nn.ModuleList([kernel.slow,kernel.up,kernel.global_affine,
                          net.embed,net.layers,net.read]).requires_grad_(True)
    return list(early.parameters()),list(late.parameters())


def objective(net,key,aux,data,reader,transform,side,progress):
    # Match the three PWC recipes exactly, including the clean and paired controls.
    loss = {"signal":"PWC0","identity":"PWC1","robust":"PWC2"}[CONFIG[key][1]]
    return previous.objective(net,loss,aux,data,reader,transform,side,progress)

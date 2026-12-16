"""Learn local real changes to the actual N5 updates. Privileged targets are train-only."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import Residual, delay, power
from repeat_fusion import repeated_reference, PERIOD
from path_n5 import PathN5
from fit import load
from panel import ACTION_ARMS as ARMS

SUPERVISED = ("AF3","AF4","AF5","AF6","AF7")
PROTECTED = ("AF4","AF5","AF6","AF7")


class ActionHead(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n=n
        self.body=nn.Sequential(nn.Conv1d(36,128,1),
                                *[Residual(128,d) for d in (1,2,4,8)])
        self.global_context=nn.Sequential(nn.AdaptiveAvgPool1d(1),nn.Conv1d(128,256,1))
        self.out=nn.Sequential(nn.SiLU(),nn.Conv1d(128,n,1))
        nn.init.zeros_(self.out[-1].weight)
        nn.init.zeros_(self.out[-1].bias)
        self.register_buffer("cap",torch.tensor([.5,.5,.5,.15,.15][:n]))

    @staticmethod
    def features(z,a,b,r,y,s):
        # Six energies and fifteen complex correlations. No absolute carrier phase.
        blocks=[x.reshape(len(z),-1,64) for x in (z,a,b,r,y,s)]
        energies=[power(v).mean(-1)+1e-7 for v in blocks]
        values=[p.log() for p in energies]
        for i,left in enumerate(blocks):
            for j in range(i):
                cross=(left*blocks[j].conj()).mean(-1)/(energies[i]*energies[j]).sqrt()
                values.extend((cross.real,cross.imag))
        return torch.stack(values,1)

    def directions(self,a,b,repeated,z):
        return (a,b,repeated,z,1j*z)[:self.n]

    def encode_blocks(self,x):
        return self.body(x)

    def forward(self,z,a,b,y,s,timing):
        # Conditioning statistics cannot be optimized to make their own targets easier.
        with torch.no_grad():
            p=timing.softmax(1)[:,1:] if timing is not None else 0.
            raw=y+p*(delay(y,-24)-y)
            est=s+p*(delay(s,-24)-s)
            repeated=repeated_reference(z,PERIOD[int(z.size(1))])[0]-z
            x=self.features(z,a,b,repeated,raw,est)
        h=self.encode_blocks(x)
        alpha,beta=self.global_context(h).chunk(2,1)
        gain=self.out(h*(1+.5*alpha.tanh())+beta).transpose(1,2).tanh()*self.cap
        basis=torch.stack(self.directions(a,b,repeated,z),1)
        weights=F.interpolate(gain.transpose(1,2),size=z.size(1),mode="linear",align_corners=False)
        out=z+(basis*weights).sum(1)
        return out,(gain,z.detach(),basis.detach())


class ActionN5(PathN5):
    def __init__(self,arm,checkpoint=None):
        if arm not in ARMS:
            raise ValueError(arm)
        super().__init__("Z0")
        if checkpoint is not None:
            load(checkpoint,self)
        if arm!="AF0":
            self.path=ActionHead(2 if arm=="AF1" else 5 if arm=="AF5" else 3)

    def parts(self,y,omit):
        prior,s,timing=self.base.recover(y,True,omit,None if omit=="repeat" else self.repeat)
        if omit=="context":
            return prior,s,timing,None
        a,b=self.context.components(y,prior,timing,skip_spectral=omit=="spectral")
        if omit=="primary":
            a=torch.zeros_like(a)
        if omit=="secondary":
            b=torch.zeros_like(b)
        z=prior+a+b
        state=None
        if self.path is not None and omit!="path":
            z,state=self.path(z,a,b,y,s,timing)
        return z,s,timing,state

    def optimizer_groups(self):
        params=list(self.base.parameters())+list(self.context.parameters())+list(self.repeat.parameters())
        groups=[dict(params=params,lr=.000012)]
        if self.path is not None:
            groups.append(dict(params=self.path.parameters(),lr=.00018))
        return groups


@torch.no_grad()
def action_target(base,basis,x,signal,offset,trace,cap):
    # Match the final physical coordinate used by the native N5 loss.
    truth=torch.where(offset[:,None].bool(),x,signal)
    n,k,l=basis.shape
    a=torch.view_as_real(basis.reshape(n,k,-1,64)).flatten(-2).transpose(1,2)
    b=torch.view_as_real((truth-base).reshape(n,-1,64)).flatten(-2).unsqueeze(-1)
    gram=a@a.transpose(-1,-2)
    rhs=a@b
    energy=trace[...,11:13].mean(1)
    fraction=energy[:,1]/energy.sum(1).clamp_min(1e-8)
    # Increase damping on severely corrupted packets using the realized signal/noise powers.
    ridge=.04+.10*fraction[:,None,None]
    penalty=ridge*gram.diagonal(dim1=-2,dim2=-1)+64e-6
    coeff=torch.linalg.solve(gram+torch.diag_embed(penalty),rhs).squeeze(-1)
    safe=torch.maximum(-cap,torch.minimum(cap,coeff))
    return torch.where((energy[:,1]>0)[:,None,None],safe,torch.zeros_like(safe))


@torch.no_grad()
def protect(current,target,gradient,cap):
    # Remove the uphill component for the frozen teacher in each block. A single
    # scale (not independent clipping) keeps the projection inside the gain box.
    delta=target-current
    unit=F.normalize(gradient,dim=-1,eps=1e-15)
    delta=delta-(unit*delta).sum(-1,True).clamp_min(0)*unit
    room=torch.where(delta>0,cap-current,current+cap).clamp_min(0)
    factor=torch.where(delta==0,torch.ones_like(delta),room/delta.abs().clamp_min(1e-15))
    return current+delta*factor.amin(-1,True).clamp_max(1.)

"""Paired directional noise restoration and low-residual local shape correction."""

import torch
from torch import nn
from torch.nn import functional as F

from .evidence_conditioned_recovery import power, bounded

DENOISE_MODES = ('direction','protected')


def iq(wave):
    return torch.stack((wave.real,wave.imag),1)


def coordinates(side, scene, w):
    size = w.shape[-1]
    if side == 'wisig':
        valid = torch.arange(size,device=w.device)[None] < size-24
        return valid | (scene[:,None]==0)
    return torch.ones_like(w.real,dtype=torch.bool)


def energy(wave, valid):
    return (wave.abs().square()*valid).sum(-1,keepdim=True)/valid.sum(-1,keepdim=True).clamp_min(1)


def block_dot(a,b,width):
    return F.avg_pool1d((a*b.conj()).real[:,None],width,width).squeeze(1)


def component_errors(edit, noise, valid, width):
    """Additive error as a squared missing projection and orthogonal energy."""
    edit, noise = edit*valid, noise*valid
    noise_energy = block_dot(noise,noise,width)
    edit_energy = block_dot(edit,edit,width)
    dot = block_dot(edit,noise,width)
    parallel_edit = dot.square()/noise_energy.clamp_min(1e-10)
    reference = noise_energy.sum(-1).clamp_min(1e-8)
    missing = (noise_energy-2*dot+parallel_edit).clamp_min(0).sum(-1)/reference
    orthogonal = (edit_energy-parallel_edit).clamp_min(0).sum(-1)/reference
    return missing, orthogonal


def structure(edit_wave,target,valid,tile):
    a,b=edit_wave*valid,target*valid
    scale = F.avg_pool1d(b.abs().square()[:,None],tile,tile).clamp_min(1e-5)
    errors=[]
    for lag in (1,2,4,8):
        error=a*a.roll(lag,-1).conj()-b*b.roll(lag,-1).conj()
        pooled = F.avg_pool1d(iq(error),tile,tile)
        errors.append(F.smooth_l1_loss(pooled/scale,torch.zeros_like(pooled),beta=.3))
    return torch.stack(errors).mean()


class Residual(nn.Module):
    def __init__(self,width,dilation):
        super().__init__()
        self.layers=nn.Sequential(nn.GroupNorm(8,width),
            nn.Conv1d(width,width,7,padding=3*dilation,dilation=dilation,groups=width),
            nn.Conv1d(width,width,1),nn.SiLU())

    def forward(self,x):
        return x+self.layers(x)


class Directional(nn.Module):
    def __init__(self, mode, width):
        super().__init__()
        if mode not in DENOISE_MODES:
            raise ValueError(mode)
        self.mode=mode
        self.stem=nn.Conv1d(11,width,7,padding=3)
        self.body=nn.Sequential(*(Residual(width,d) for d in (1,2,4,8,16,32,8,2)))
        self.edit=nn.Conv1d(width,2,1)
        self.quality=nn.Sequential(nn.Linear(width+3,width),nn.SiLU(),nn.Linear(width,1))
        nn.init.zeros_(self.edit.weight)
        nn.init.zeros_(self.edit.bias)

    def forward(self,y,delta,taps,state,peer,trust):
        norm=power(y).clamp_min(1e-8).sqrt()
        sigma=state[:,0:1].clamp_min(1e-9).sqrt()
        rho=(state[:,:3]/norm.square()).clamp_min(1e-10).log().clamp(-23.,8.)
        pre=delta/sigma
        shape=(peer-y)/norm
        state_planes=(rho/10)[:,:,None].expand(-1,-1,y.shape[-1])
        inputs=torch.cat((iq(y/norm),iq(pre),iq(shape),trust[:,None],state_planes,
                          ((y+delta).abs()/norm)[:,None]),1)
        h=self.body(self.stem(inputs))
        raw=self.edit(h)
        estimate=sigma*torch.complex(raw[:,0],raw[:,1])-delta
        tile=32 if y.shape[-1]<=512 else 128
        if self.mode=='protected':
            # Keep the complex amplitude of the repeatable component locally.
            # At low peer support, the projection is continuously disabled.
            p=peer.reshape(y.shape[0],-1,tile)
            e=estimate.reshape_as(p)
            q=trust.reshape_as(p.real).mean(-1,keepdim=True)
            coef=(e*p.conj()).mean(-1,keepdim=True)/p.abs().square().mean(-1,keepdim=True).clamp_min(1e-8)
            estimate=(e-(q*1.5).clamp_max(.85)*coef*p).reshape_as(y)
        edit=bounded(estimate,1.2*sigma)
        quality=self.quality(torch.cat((h.detach().mean(-1),rho),1)).clamp(-22.,4.)
        return y-edit, quality


def direction_objective(model,args,z,valid):
    y=args[0]
    estimate, quality=model(*args)
    noise=y-z
    tile=32 if y.shape[-1]<=512 else 128
    missing,cross=component_errors(y-estimate,noise,valid,tile)
    target=(energy(estimate.detach()-z,valid)/energy(y,valid).clamp_min(1e-8)).clamp_min(1e-9).log()
    orthogonal_weight=1.15 if model.mode=='direction' else 1.85
    loss=missing.mean()+orthogonal_weight*cross.mean()+.075*F.smooth_l1_loss(quality,target)
    if model.mode=='protected':
        loss=loss+1.5*structure(estimate,z,valid,tile)
    return loss


def gauge(x,z,valid):
    corr=(x.conj()*z*valid).sum(-1,keepdims=True)
    phase=torch.where(corr.abs()>1e-8,corr/corr.abs().clamp_min(1e-8),torch.ones_like(corr))
    ratio=(energy(z,valid)/energy(x,valid).clamp_min(1e-8)).sqrt()
    return (phase*ratio*x-z)*valid


class LocalShape(nn.Module):
    """A small per-position complex FIR correction with no common complex gain."""
    def __init__(self,width):
        super().__init__()
        self.stem=nn.Conv1d(12,width,7,padding=3)
        self.body=nn.Sequential(*(Residual(width,d) for d in (1,2,4,8,4)))
        self.head=nn.Conv1d(width,10,1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self,restored,y,taps,peer,trust,log_error):
        level=power(restored).clamp_min(1e-8).sqrt()
        u=restored/level
        padding=F.pad(u[:,None],(2,2),mode='reflect').squeeze(1).unfold(-1,5,1)
        taps_phase=taps[:,3:6,None].expand(-1,-1,y.shape[-1])
        inputs=torch.cat((iq(u),iq((y-restored)/level),iq(peer/level),trust[:,None],
                          taps_phase.real,taps_phase.imag.mean(1,keepdim=True),
                          (log_error/10)[:,:,None].expand(-1,-1,y.shape[-1])),1)
        hidden=self.body(self.stem(inputs))
        coef=self.head(hidden).tanh().transpose(1,2)
        delta=(padding*torch.complex(coef[...,:5],coef[...,5:])).sum(-1)*level*.12
        tile=32 if y.shape[-1]<=512 else 128
        d=delta.reshape(y.shape[0],-1,tile)
        p=restored.reshape_as(d)
        common=(d*p.conj()).mean(-1,keepdim=True)/p.abs().square().mean(-1,keepdim=True).clamp_min(1e-8)
        return bounded((d-common*p).reshape_as(y),.14*level)

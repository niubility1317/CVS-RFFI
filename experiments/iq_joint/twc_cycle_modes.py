"""A low-rank periodic synthesis of the teacher's clean covariance inside a burst inverse."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from cycle_posterior import PERIOD, RANK
from iq_inverse import delay, gradient
from panel import CYCLIC_SUBSPACE_ARMS as KEYS
from sfx5_mobile import rms, phase_fit
from sfx5_observation import CompressedContext
import twc_multipath as mp
from wave_consistency import coherent


WIDTH = 12
CONFIG = dict(zip(KEYS,(
    (kind,loss)
    for kind in ("features","direct","canonical","third")
    for loss in ("signal","modes","paired")
),strict=True))
NAMES = mp.NAMES[:-1]+("mode_loss","clean_loss","gradient")


def unit(z):
    mag = z.abs()
    return torch.where(mag>1.e-7,z/mag.clamp_min(1.e-7),torch.ones_like(z))


class CycleBasis(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n = n
        self.period = PERIOD[n]
        self.pad = (-n)%self.period
        count = (n+self.pad)//self.period
        self.register_buffer("phase",torch.zeros(WIDTH,self.period,dtype=torch.complex64))
        self.register_buffer("mix",torch.zeros(RANK,count*WIDTH,dtype=torch.complex64))
        self.register_buffer("energy",torch.ones(RANK))

    @torch.no_grad()
    def fit(self,basis,eigen):
        # Low-rank approximation of the square root of the source covariance.
        # The last cycle is incomplete on some inputs. Whiten only actual samples.
        if (basis.shape!=(RANK,self.n) or eigen.shape!=(RANK,)
                or not (eigen>0).all() or not torch.isfinite(basis).all()):
            raise ValueError("Unexpected teacher modes")
        root = basis.cpu().cdouble()*eigen.cpu().double().sqrt()[:,None]
        a = F.pad(root,(0,self.pad)).reshape(-1,self.period)
        _,_,v = torch.linalg.svd(a,full_matrices=False)
        phase = v[:WIDTH]
        small = a@phase.mH
        approx = (small@phase).reshape(RANK,-1)[:,:self.n]
        left,s,_ = torch.linalg.svd(approx,full_matrices=False)
        if s[-1]<1.e-9 or not torch.isfinite(s).all():
            raise ValueError("Collapsed source covariance")
        self.phase.copy_(phase)
        self.mix.copy_((left.mH@small.reshape(RANK,-1))/s[:,None])
        self.energy.copy_(s.square())
        return float(s.square().sum()/root.abs().square().sum())

    def analysis(self,x):
        chunks = F.pad(x,(0,self.pad)).reshape(-1,self.period)
        return (chunks@self.phase.mH).reshape(*x.shape[:-1],-1)@self.mix.mH

    def synthesis(self,u):
        parts = (u@self.mix).reshape(-1,WIDTH)@self.phase
        return parts.reshape(*u.shape[:-1],-1)[...,:self.n]


class ModalUpdate(nn.Module):
    def __init__(self):
        super().__init__()
        self.index = nn.Parameter(torch.randn(1,RANK,32)*.03)
        self.project = nn.Linear(12,32)
        self.qkv = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,96))
        self.merge = nn.Linear(32,32)
        self.read = nn.Sequential(nn.LayerNorm(32),nn.Linear(32,64),nn.SiLU(),nn.Linear(64,2))
        nn.init.normal_(self.read[-1].weight,std=.002)
        nn.init.zeros_(self.read[-1].bias)

    def forward(self,frame,x,meas,residual,correction,shift):
        code = frame.analysis(torch.stack((x,meas,residual,correction),1))
        phase = unit(code[:,0,:1]).detach()
        scale = (frame.energy+.002).sqrt()
        local = code/(scale*phase[:,None])
        noise = residual.abs().square().mean(1,True)
        signals = torch.view_as_real(local.transpose(1,2)).flatten(2).clamp(-8,8)
        state = torch.cat((shift,(noise+1.e-5).log()/6,code[:,0,:1].abs()/math.sqrt(frame.n)),1)
        energy = scale.log()[None,:,None].expand(len(x),-1,1)/4
        features = torch.cat((signals,state[:,None].expand(-1,RANK,-1),energy),2)
        z = self.project(features)+self.index
        q,k,v = self.qkv(z).reshape(len(z),RANK,3,4,8).permute(2,0,3,1,4).unbind(0)
        h = F.scaled_dot_product_attention(q,k,v).transpose(1,2).reshape_as(z)
        out = self.read(z+self.merge(h)).tanh()
        move = torch.complex(out[...,0],out[...,1])*scale*phase
        pilot = F.pad(phase*math.sqrt(frame.n),(0,RANK-1))
        raw = torch.stack((pilot,code[:,0],code[:,1],move),1)
        return phase,frame.synthesis(raw).unbind(1)


class ModalStudent(mp.MultipathStudent):
    def __init__(self,key,n,prior=None):
        super().__init__("MPA9",None if prior is None else prior.base)
        self.kind = CONFIG[key][0]
        self.frame = CycleBasis(n)
        if prior is not None:
            self.retained = self.frame.fit(prior.cycle.basis,prior.cycle.eigen)
        self.base.context.kernel = CompressedContext(self.base.context.kernel,48)
        self.modal = ModalUpdate()
        self.embed = nn.Conv2d(30*4,64,1)

    def coordinates(self,initial):
        return None

    def channel(self,x,y,valid):
        return (*mp.echo_features(x,y,valid),[],None)

    def condition(self,hidden,context):
        return hidden

    def details(self,y,initial,logit):
        n = y.size(1)
        if n!=self.frame.n or y.ndim!=2 or not y.is_complex():
            raise ValueError("Input must match the native aperture")
        period = PERIOD[n]
        obs = self.base.context(y,initial,logit)
        scale = rms(obs)
        raw = y/rms(y)
        shift = logit.softmax(1)[:,1:]
        aligned = raw+shift*(delay(raw,-24)-raw)
        valid = 1-shift*(torch.arange(n,device=y.device)>=n-24).float()
        rotation = self.coordinates(initial)
        z = obs
        if rotation is not None:
            z = z*rotation.conj()
            raw = raw*rotation.conj()
            aligned = aligned*rotation.conj()
        ref = coherent(aligned,period)
        count = getattr(self, "refinement_steps", 3 if self.kind=="third" else 2)
        edits = 0
        for _ in range(count):
            u = z/scale
            residual,adjoint,correction,extra,context = self.channel(u,aligned,valid)
            phase,(pilot,pu,py,move) = self.modal(self.frame,u,aligned,residual,correction,shift)
            signals = [u,raw,aligned,aligned-u,gradient(u),ref,coherent(u,period)-u,
                       residual,adjoint,correction,pilot,pu-u,py-pu,move,*extra]
            values = torch.stack(signals,1)
            rotate = self.kind in ("canonical","third")
            if rotate:
                values = values*phase.conj()[:,None]
            x = torch.view_as_real(values).transpose(2,3).flatten(1,2)
            x = torch.cat((x,valid[:,None],shift[:,:,None].expand(-1,1,n)),1)
            x = F.pad(x,(0,self.frame.pad)).reshape(len(y),x.size(1),-1,period//4,4)
            hidden = self.embed(x.permute(0,1,4,2,3).flatten(1,2))
            h = self.layers(self.condition(hidden,context))
            q = self.read(h).reshape(len(y),6,4,-1,period//4).permute(0,1,3,4,2)
            q = q.flatten(2)[:,:,:n]
            step = torch.complex(q[:,::2],q[:,1::2])
            if rotate:
                step = step*phase[:,None]
            update = .09*step[:,0]
            if self.kind!="features":
                update = update+.22*move
            z = z+scale*update/count
            edits = edits+(.035/count)*scale[:,None]*step[:,1:]
        h = h.flatten(2)[:,:,:n//4].transpose(1,2)
        if rotation is not None:
            z = z*rotation
            edits = edits*rotation[:,None]
        return z+edits.sum(1),obs,z,edits,h


def groups(net):
    first,late = mp.groups(net)
    return first,late+list(net.modal.requires_grad_(True).parameters())


def objective(net,key,aux,data,reader,transform,side,progress):
    details = net.details(data["y"],data["initial"],data["logit"])
    loss,log = mp.previous.objective(net,"PWC0",aux,data,reader,transform,side,progress,
                                     details=details)
    result = details[0]
    out = result/rms(result)
    def difference(t):
        return out-phase_fit(t/rms(t),out)
    err = difference(data["final"])
    # The small variance floor retains weak modes without making null modes dominant.
    unit_err = net.frame.analysis(err)/(net.frame.energy+.002).sqrt()
    modes = (torch.sqrt(unit_err.abs().square()+.01)-.1).mean()
    clean = difference(data["paired_iq"]).abs().square().mean()
    style = CONFIG[key][1]
    if style!="signal":
        loss = loss+min(1.,progress/.35)*.012*modes
    if style=="paired":
        loss = loss+.25*clean
    return loss,torch.cat((loss.detach().reshape(1),log[1:],modes.detach().view(1),
                            clean.detach().view(1)))

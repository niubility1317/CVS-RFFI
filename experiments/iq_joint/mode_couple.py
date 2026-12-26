"""Estimate a complex response across the repetition modes of the same packet."""
import torch
from torch import nn
from folded_edit import PARENT,grouped,rms,wave_error,product
import folded_edit as folded
import frame_guard as base
from panel import COUPLED_MODE_ARMS as KEYS
from ramp_field import reference_rotation

CONFIG = dict(zip(KEYS,("diagonal","coupled","diagonal_slope","coupled_slope"),strict=True))


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Invalid mode coupling arm")
    return (KEYS[i],)


def channels(u,r,coupled):
    # A and R are in the same estimated left singular basis.
    p = u.size(2)
    energy_u = u.abs().square().mean(2)
    energy_r = r.abs().square().mean(2)
    nu,nr = [(v.sum(1,True)+.001*v.size(1)) for v in (energy_u,energy_r)]
    residual = product(r,r.mH)/(p*nr[:,:,None])
    cross = product(u,r.mH)/(p*(nu*nr).sqrt()[:,:,None])
    if not coupled:
        residual,cross = [torch.diag_embed(t.diagonal(dim1=-2,dim2=-1)) for t in (residual,cross)]
    response = torch.stack((u,r,product(residual,u),product(cross,r)),2)
    au,ar = energy_u/nu,energy_r/nr
    overlap = cross.diagonal(dim1=-2,dim2=-1)
    local = (au,ar,au.sqrt(),ar.sqrt(),overlap.real,overlap.imag,
             (energy_u+.0001).log()*.1,(energy_r+.0001).log()*.1)
    packet = (au[:,-1:],au[:,-2:-1],(nr/energy_r.size(1)).log1p(),ar.amax(1,True))
    code = torch.stack((*local,*(v.expand_as(au) for v in packet)),2)
    return code,response


class JointModes(folded.SpectralEdit):
    def __init__(self,coupled):
        nn.Module.__init__(self)
        self.coupled = coupled
        self.net = nn.Sequential(nn.Linear(12,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                 nn.Linear(64,32),nn.SiLU(),nn.Linear(32,8))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def block(self,x,e,p):
        a,r = [t.reshape(len(x),-1,p) for t in (x,e)]
        basis = torch.linalg.eigh(product(a,a.mH)/p).eigenvectors
        u,r = product(basis.mH,torch.cat((a,r),2)).split(p,dim=2)
        code,modes = channels(u,r,self.coupled)
        gain = self.net(code).tanh().reshape(len(x),a.size(1),4,2)
        delta = (torch.view_as_complex(gain.contiguous())[:,:,:,None]*modes).sum(2)
        return product(basis,delta).flatten(1)


class Recovery(folded.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG or n not in (256,8192):
            raise ValueError("Invalid mode coupling model")
        nn.Module.__init__(self)
        self.key,self.n = key,n
        self.backbone = backbone.eval().requires_grad_(False)
        self.frames = JointModes(key in KEYS[1::2])


def objective(k,z,x,anchor,clean_logits,base_logits,reader,y,pairs):
    if k not in KEYS:
        raise ValueError("Wrong objective")
    if k in KEYS[2:]:
        x = x*reference_rotation(anchor,x).conj()
    return base.objective("SFQ2",z,x,anchor,clean_logits,base_logits,reader,y,pairs)

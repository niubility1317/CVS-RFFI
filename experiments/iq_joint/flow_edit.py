"""Conditional transport between a frozen waveform and a phase-matched source endpoint."""
import torch
from torch import nn
from band_repair import align,rms
from cycle_field import PERIOD
from frame_phase import innovation
from frame_guard import PARENT,grouped,wave_error
from iq_inverse import delay,Residual
from panel import FLOW_EDIT_ARMS as KEYS
from ramp_field import reference_rotation
import frame_guard as base

CONFIG = dict(zip(KEYS,("direct","transport","direct_guarded","transport_guarded"),strict=True))
LIMIT = .08
STEPS = 4


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Unknown transport arm")
    return (KEYS[i],)


def project(u,d):
    # Remove scalar complex gain and limit the movement from the starting waveform.
    d = d-u*(d*u.conj()).mean(1,True)
    return d*(LIMIT/rms(d)).clamp_max(1.)


class Velocity(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Conv1d(14,64,8,stride=4,padding=2),
                                 *[Residual(64,d) for d in (1,4,16,4)],
                                 nn.GroupNorm(8,64),nn.SiLU(),nn.Conv1d(64,48,1))
        nn.init.zeros_(self.net[-1].bias)
        nn.init.zeros_(self.net[-1].weight)

    def forward(self,y,state,t):
        a = state/rms(state)
        b = innovation(y,a)
        p = PERIOD[y.size(1)]
        # Equivariant complex dictionary. The features are invariant to common phase.
        others = (b,delay(a,-1),delay(a,1),delay(a,-p),delay(a,p))
        cross = torch.stack(others,1)*a.conj()[:,None]
        values = torch.cat((a.abs()[:,None],b.abs()[:,None],cross.real,cross.imag,
                            t[:,None].expand(-1,-1,y.size(1)),
                            (1.-t).square()[:,None].expand(-1,-1,y.size(1))),1)
        code = self.net(values).reshape(len(y),6,2,4,-1).transpose(-1,-2).flatten(3)
        gains = torch.complex(code[:,:,0].tanh(),code[:,:,1].tanh())
        v = (gains*torch.stack((a,*others),1)).sum(1)
        return .04*v


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if n not in PERIOD or key not in KEYS:
            raise ValueError("Unknown waveform or flow method")
        self.key,self.n = key,n
        self.backbone = backbone.eval().requires_grad_(False)
        self.frames = Velocity()
        self.steps = STEPS if key in KEYS[1::2] else 1

    def correct(self,y,z):
        scale = rms(z)
        u = z/scale
        delta = torch.zeros_like(u)
        for j in range(self.steps):
            t = u.real.new_full((len(u),1),j/self.steps)
            v = self.frames(y,u+delta,t)
            delta = project(u,delta+v/self.steps)
        return z+delta*scale

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Expected one native complex packet per row")
        return self.correct(y,self.backbone(y))


def times(steps,device):
    if steps not in (1,STEPS):
        raise ValueError("Invalid time grid")
    t = torch.randint(steps,(14,1),device=device).float()/steps
    return torch.cat((t[:12],t))


def training(net,y,z,x,clean,original,reader):
    if len(y)!=26 or x.shape!=z.shape or x.shape!=y.shape:
        raise ValueError("Expected 12 paired observations and two clean anchors")
    scale = rms(z)
    u = z/scale
    slope = reference_rotation(z,x)
    target = align((x/rms(x))*slope.conj(),u)
    d = project(u,target-u)
    # Synthetic clean controls are anchored to their original BTL1 decisions.
    d[-2:] = 0.
    t = times(net.steps,z.device)
    state = u+t*d
    field = net.frames(y,state,t)
    endpoint = z+scale*project(u,t*d+(1.-t)*field)
    mode = "SFQ3" if net.key in KEYS[2:] else "SFQ0"
    loss,trace = base.objective(mode,endpoint,u+d,z,clean,original,reader,y,12)
    velocity = (field-d).abs().square().mean()
    loss = loss+velocity
    trace[0] = loss.detach()
    return loss,torch.cat((trace,velocity.detach().view(1)))

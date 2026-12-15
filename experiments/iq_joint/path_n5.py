"""A path-conditioned correction inside N5. No simulator tensors enter forward."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import iq, power, delay, gradient, Residual
from many import Many, Pyramid
from panel import PATH_ARMS as ARMS

RUN = "20261215-phase1-iq-path-n5-wisig-lora-m16-r31"
SPECTRAL = ("Z1","Z5","Z7")
WIDE = ("Z6","Z7")
PHYSICAL = ("Z3","Z4","Z5","Z6","Z7")


class ChannelPath(nn.Module):
    """Estimate the state of a received 64-sample interval, then correct its local filters."""
    def __init__(self,width):
        super().__init__()
        self.encode = nn.Sequential(nn.Conv1d(10,64,8,4,2),Residual(64,1),
                      nn.Conv1d(64,128,8,4,2),Residual(128,1),nn.Conv1d(128,width,8,4,2),
                      *[Residual(width,d) for d in (1,2,4,8)])
        self.estimate = nn.Conv1d(width,16,1)
        self.filter = nn.Sequential(nn.Conv1d(width+16,128,1),nn.SiLU(),
                                    nn.Conv1d(128,18,1))
        nn.init.zeros_(self.filter[-1].weight)
        nn.init.zeros_(self.filter[-1].bias)

    def forward(self,y,s):
        rms = power(y).mean(1,True).clamp_min(1e-10).sqrt()
        obs,signal = y/rms,s/rms
        a = obs*delay(obs,1).conj()
        h = self.encode(torch.cat([iq(w) for w in
            (obs,signal,obs-signal,gradient(signal),a/(1+power(a)).sqrt())],1))
        state = self.estimate(h)
        v = self.filter(torch.cat((h,state),1)).tanh()
        # Interpolate complex coefficients, not output waveforms.
        weights = F.interpolate(v,
                                size=y.shape[-1],mode="linear",align_corners=False)
        weights = torch.complex(weights[:,::2],weights[:,1::2])
        bases = (s,y-s,s.conj())
        response = sum(w[:,0]*x + .25*(w[:,1]*delay(x,1)+w[:,2]*delay(x,-1))
                       for w,x in zip(weights.chunk(3,1),bases))
        return .12*response,state.transpose(1,2)


class PathN5(Many):
    def __init__(self,key):
        if key not in ARMS:
            raise ValueError(key)
        super().__init__("N5")
        if key in WIDE:
            self.context.kernel = Pyramid(self.context.kernel.local,mid=160,deep=384)
        self.path = None if key in ("Z0","Z1") else ChannelPath(256 if key in WIDE else 192)

    def optimizer_groups(self):
        groups = super().optimizer_groups()
        if self.path is not None:
            groups.append({"params":self.path.parameters(),"lr":.00032})
        return groups

    def parts(self,y,omit):
        z,s,timing = self.base.recover(y,True,omit,None if omit=="repeat" else self.repeat)
        state = None
        if self.path is not None and omit!="path":
            delta,state = self.path(y,s)
            p = timing.softmax(1)[:,1:] if timing is not None else 0.
            # Keep the physical target in the received frame. Move only its
            # predicted update into the same coordinate system as N5's prior.
            z = z + delta + p*(delay(delta,-24)-delta)
            s = s + delta
        if omit!="context":
            z = self.context(y,z,timing,omit)
        return z,s,timing,state

    def training_parts(self,y):
        return self.parts(y,"")

    def forward(self,y,*,aux=False,omit=""):
        z,s,timing,_ = self.parts(y,omit)
        return (z,s,timing) if aux else z


def scaled_targets(trace):
    # Dimensionless targets. These transforms use fixed units, never pooled dataset statistics.
    power_db = torch.log10(trace[...,11:13].clamp_min(1e-6))/3.
    return torch.cat((torch.asinh(trace[...,:6]),torch.log1p(trace[...,6:9])/2.,
           torch.asinh(trace[...,9:11]*100),power_db,
           torch.asinh(trace[...,13:14]*4096),trace[...,14:15]/20.,trace[...,15:]),-1)


def spectral_regret(estimate,y,s):
    """Penalize excess complex error over leaving a bin unchanged or suppressing it."""
    def spec(x):
        return torch.fft.fft(x.reshape(len(x),-1,64),norm="ortho")
    reference = spec(s)
    noise = spec(y-s)
    energy,disturbance = power(reference),power(noise)
    error = power(spec(estimate)-reference)
    floor = .001*energy.mean(-1,keepdim=True)+1e-7
    excess = F.relu(error-torch.minimum(energy,disturbance))
    return (excess/(energy+disturbance+floor)).mean()


def penalty(arm,state,estimate,y,s,trace):
    cost = 0.
    if arm in PHYSICAL:
        teacher = scaled_targets(trace)
        if arm=="Z3":
            state,teacher = state[...,11:13],teacher[...,11:13]
        cost = .18*F.smooth_l1_loss(state,teacher,beta=.15)
    if arm in SPECTRAL:
        cost = cost + .08*spectral_regret(estimate,y,s)
    return cost

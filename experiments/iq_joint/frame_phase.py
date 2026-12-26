"""Separate source-only phase references from deployment-time delay estimation."""
import torch
import frame_guard as base
from frame_guard import PARENT, grouped, rms, wave_error
from panel import FRAME_PHASE_ARMS as KEYS
from ramp_field import reference_rotation
from iq_inverse import delay

CONFIG = dict(zip(KEYS,("slope_loss","delay_input","slope_loss_delay_input"),strict=True))


def group_keys(index):
    if index not in range(len(KEYS)):
        raise ValueError("Unknown phase study group")
    return (KEYS[index],)


def innovation(y, u):
    # Two onsets from the existing physical signal model. Fit one complex scalar
    # per overlap, then average the coherent residuals by explained power.
    v = y/rms(y)
    observed = torch.stack((v, delay(v,-24)),1)
    m = torch.ones_like(v.real)
    mask = torch.stack((m,delay(m,-24)),1)
    ref = u[:,None]*mask
    cross = (ref*observed.conj()).mean(2,True)
    power = observed.abs().square().mean(2,True).clamp_min(1.e-8)
    target = ref.abs().square().mean(2,True).clamp_min(1.e-8)
    strength = (cross.abs().square()/(power*target)).clamp(0.,1.)
    weights = torch.softmax(16*strength,1)*strength
    return ((observed*(cross/power)-ref)*weights).sum(1)


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Wrong phase recipe")
        super().__init__("SFQ3",backbone,n)
        self.key = key

    def correct(self,y,z):
        if self.key==KEYS[0]:
            return super().correct(y,z)
        u = z/rms(z)
        return self.edit(z,u,innovation(y,u))


def objective(k,z,x,anchor,clean_logits,base_logits,reader,y,pairs):
    # Rotate only the target of the waveform loss. The guidance and the exported
    # output stay in the original IQ frame. No clean reference at inference.
    if k not in CONFIG:
        raise ValueError("Wrong phase objective")
    if k!=KEYS[1]:
        x = x*reference_rotation(anchor,x).conj()
    return base.objective("SFQ3",z,x,anchor,clean_logits,base_logits,reader,y,pairs)

"""Paired source reference only. Restore no carrier from another packet at inference."""
import torch
from torch.nn import functional as F


@torch.no_grad()
def reference_rotation(z,clean):
    # RPA reference_rotation, 20261224-phase1-iq-rampfield-wisig-lora-m16-r01.
    from inherited import rms
    cross=clean*(z/rms(z)).conj()
    blocks=cross.reshape(len(z),-1,32).mean(-1)
    bins=16*blocks.shape[1]
    spec=torch.fft.fft(blocks,n=bins).abs()
    peak=spec.argmax(1)
    row=torch.arange(len(z),device=z.device)
    left,mid,right=(spec[row,(peak+i)%bins] for i in (-1,0,1))
    offset=.5*(right-left)/(2*mid-left-right).clamp_min(1.e-8)
    freq=(torch.fft.fftfreq(bins,device=z.device)[peak]+offset.clamp(-.5,.5)/bins)/32
    angle=2*torch.pi*freq[:,None]*torch.arange(z.size(1),device=z.device)
    return torch.polar(torch.ones_like(angle),angle)


def physical_target(frame,ctx,clean):
    # Put the source reference in PGT2's frame, keeping the estimated packet untouched.
    matched=clean*reference_rotation(ctx[0],clean).conj()
    return torch.cat((frame.target(ctx,clean),frame.target(ctx,matched)),1)


def target_for(arm,target):
    return target[:,:128] if arm=="CONST" else target[:,128:]


def gain_only(delta,features):
    # The first 128 entries are the real and imaginary PGT2 coefficients.
    # Whitened PGT2 and delta use positive real scales, so their phases are unchanged.
    ref=features[:,:128].reshape(-1,64,2)
    x=delta.reshape_as(ref)
    gain=(x*ref).sum(-1,keepdim=True)/ref.square().sum(-1,keepdim=True).clamp_min(1.e-8)
    return (ref*gain.clamp(-.25,.25)).flatten(1)


def regularizer(arm,code,delta,gradient):
    if arm=="SPREAD":
        # A per-coordinate floor only on the propagation code, in training batches.
        s=(code.flatten(0,1).var(0,unbiased=False)+1.e-5).sqrt()
        return .15*F.relu(.35-s).square().mean()
    if arm=="GUARD":
        # Suppress only movement predicted to increase frozen clean-feature discrepancy.
        return .20*F.relu((delta*gradient).sum(1)).square().mean()
    return delta.new_zeros(())

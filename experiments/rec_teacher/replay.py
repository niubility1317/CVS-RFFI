"""Privileged source losses only. No metadata inputs to the deployed model."""
import torch
from torch.nn import functional as F


def apply(z, kernel, taps, mirror):
    # Match the generator's causal convolution followed by one crop at sample 24.
    width = kernel.size(-1)
    x = F.pad(z,(0,24))
    if kernel.size(1)==1:
        prefix = x[:,1:width].flip(1)
        x = torch.cat([prefix,x],1)
    else:
        x = F.pad(x,(width-1,0))
    # Circular FFT equals linear convolution on the fully overlapped suffix.
    nfft = 1 << (x.shape[-1]-1).bit_length()
    y = torch.fft.ifft(torch.fft.fft(x,n=nfft)[:,None,:]*torch.fft.fft(kernel,n=nfft),n=nfft)
    trimmed = y[:,:,width-1+24:width-1+24+z.size(-1)]
    u = (taps*trimmed).sum(1)
    return u+mirror*u.conj()


def aligned(y, ref):
    gain = (ref*y.conj()).mean(-1,keepdim=True)
    return y*gain/gain.abs().clamp_min(1e-8)


def cycle(z, x, kernel, taps, mirror, quiet):
    restored = apply(aligned(z,x),kernel,taps,mirror)
    return ((restored-quiet).abs().square().mean(-1) /
            quiet.abs().square().mean(-1).clamp_min(1e-7)).log1p().mean()


def tangent(teacher, data):
    clean,obs = data.split(2,dim=1)
    out = teacher(obs.flatten(0,1)).reshape_as(obs)
    ref = clean.mean(1,keepdim=True)
    derivative = aligned(out,ref).diff(dim=1)[:,0]
    target = clean.diff(dim=1)[:,0]
    energy = target.abs().square().mean(1).clamp_min(1e-9)
    gain = (derivative.abs().square().mean(1)/energy).clamp_min(1e-10).sqrt()
    cosine = (derivative*target.conj()).real.mean(1)/(gain*energy)
    error = ((derivative-target).abs().square().mean(1)/energy).log1p()
    return error.mean(),gain.mean(),cosine.mean()

"""Symmetric, window-aligned candidate generation for two IQ recovery paths."""

import torch
from torch.nn import functional as F


FAMILIES = ("unaligned", "phase_zero", "short_integer", "long_fractional")
PARTS = ("amplitude", "phase", "joint")
ENDPOINTS = ("dura", "real_gain")
RAW = ("raw25", "raw50", "raw75")
LABELS = ENDPOINTS + RAW + tuple(
    f"{family}_{part}_{direction}" for family in FAMILIES for part in PARTS for direction in ("dura_ref", "gain_ref")
)


def overlap(x, length):
    """Fold hop-half windows whose centers start at sample zero."""
    width = x.shape[-1]
    folded = F.fold(x.transpose(-1, -2), (1, length+width), (1,width), stride=(1,width//2))
    return folded[:,0,0,width//2:width//2+length]


def power(x):
    return x.abs().square().mean(-1)


def local_alignment(waves, width, radius, fractional=False, derotate=True):
    b, pair, n = waves.shape
    ref = waves.flatten(0,1)
    donor = waves.flip(1).flatten(0,1)
    offset = torch.arange(width, device=waves.device)
    center = torch.arange(0,n,width//2,device=waves.device)
    # One last right-edge window is needed by fold on a symmetrically padded packet.
    center = torch.cat((center,center[-1:]+width//2))
    positions = center[:,None] + offset - width//2
    valid = (positions>=0)&(positions<n)
    a = ref[:,positions.clamp(0,n-1)]
    win = torch.hann_window(width,periodic=False,device=waves.device,dtype=ref.real.dtype)
    weight = valid * win
    shift = torch.arange(-radius,radius+1,device=waves.device)
    grid = positions[:,None,:] + shift[None,:,None]
    use = weight[:,None] * ((grid>=0)&(grid<n))
    banks = donor[:,grid.clamp(0,n-1)]
    ac = a[:,:,None].conj()
    cross = (ac*banks*use).sum(-1)
    aa = (ac.abs().square()*use).sum(-1)
    bb = (banks.abs().square()*use).sum(-1)
    corr = cross.abs() / (aa*bb).clamp_min(1e-12).sqrt()
    fit = corr - .012*shift.abs()
    k = fit.argmax(-1)
    delta = (k-radius).to(ref.real.dtype)
    if fractional and radius:
        prev = corr.gather(-1,(k-1).clamp_min(0)[...,None]).squeeze(-1)
        best = corr.gather(-1,k[...,None]).squeeze(-1)
        after = corr.gather(-1,(k+1).clamp_max(2*radius)[...,None]).squeeze(-1)
        curvature = (2*best-prev-after).clamp_min(1e-5)
        frac = (.5*(after-prev)/curvature).clamp(-.5,.5)
        sub_sample = (k>0)&(k<2*radius)&(best<.99995)
        delta = delta + torch.where(sub_sample,frac,0.)
    coord = positions + delta[...,None]
    lo = coord.floor()
    alpha = (coord-lo).clamp(0,1)
    left = lo.long().clamp(0,n-1).flatten(1)
    right = (lo.long()+1).clamp(0,n-1).flatten(1)
    d = donor.gather(1,left).reshape_as(a)*(1-alpha) + donor.gather(1,right).reshape_as(a)*alpha
    use_aligned = weight * ((coord>=0)&(coord<=n-1))
    cd = (a.conj()*d*use_aligned).sum(-1)
    ca = (a.abs().square()*use_aligned).sum(-1)
    cb = (d.abs().square()*use_aligned).sum(-1)
    coherence = (cd.abs()/(ca*cb).clamp_min(1e-12).sqrt()).clamp(0,1)
    if derotate:
        d = d * torch.polar(torch.ones_like(coherence),-torch.angle(cd))[...,None]
    confidence = ((coherence-.18)/.64).clamp(0,1)
    duration = (use_aligned > 0).sum(-1)
    confidence = confidence * (duration >= width//4)
    # Silence windows provide no phase evidence; suppress each sample's phase update there.
    floor = .035*power(ref).clamp_min(1e-10).sqrt()[:,None,None]
    mag = (d.abs()+floor)/(a.abs()+floor)
    local_gain = .60*(mag.log().clamp(-.72,.72))
    activity = (torch.minimum(a.abs(),d.abs())/(4*floor)).clamp(0,1)
    local_phase = .70*torch.angle(d*a.conj()).clamp(-1.05,1.05)*activity
    merge = use_aligned * confidence[...,None]
    norm = overlap(weight.expand_as(a.real), n).clamp_min(1e-6)
    gains = overlap(merge*local_gain,n).reshape(b,pair,n)/norm.reshape(b,pair,n)
    phase = overlap(merge*local_phase,n).reshape(b,pair,n)/norm.reshape(b,pair,n)
    return gains, phase, coherence.reshape(b,pair,-1), delta.reshape(b,pair,-1)


def capped_scale(waves, received, g, theta):
    level = power(received).clamp_min(1e-10).sqrt()[:,None]
    amp = waves * g.exp()
    temp = amp - waves
    a = waves + temp * (.14*level/power(temp).clamp_min(1e-14).sqrt()).clamp_max(1)[...,None]
    # |exp(i theta)-1| <= |theta| gives a direct upper bound on the RMS.
    radius = power(waves.abs()*theta).clamp_min(1e-14).sqrt()
    t = theta*(.14*level/radius).clamp_max(1)[...,None]
    rotation = torch.polar(torch.ones_like(t),t)
    return a, waves*rotation, a*rotation


def local_candidates(received, endpoints):
    n = endpoints.shape[-1]
    if n not in (256,8192) or endpoints.shape!=(received.shape[0],2,n):
        raise ValueError("Expected a 256- or 8192-sample pair of competing recovery outputs")
    short = 32 if n==256 else 128
    specs = ((short,0,False,False),(short,0,False,True),
             (short,2 if n==256 else 4,False,True),(2*short,3 if n==256 else 6,True,True))
    raw = torch.cat(tuple((1-w)*endpoints[:,0:1]+w*endpoints[:,1:2] for w in (.25,.5,.75)),dim=1)
    waves = [endpoints,raw]
    stats = []
    for width,radius,fractional,derotate in specs:
        g,t,coherence,lag = local_alignment(endpoints,width,radius,fractional,derotate)
        waves.extend(capped_scale(endpoints,received,g,t))
        stats.append(torch.stack((coherence.mean((-1,-2)),lag.abs().mean((-1,-2)),
                                  (lag.abs()>.25).float().mean((-1,-2))),1))
    return torch.cat(waves,dim=1), torch.stack(stats,1)


def evidence(y, candidates):
    """Use candidate-observation and candidate-set evidence equally for all columns."""
    n=y.shape[-1]
    width=32 if n==256 else 128
    scale=power(y).clamp_min(1e-8).sqrt()
    x=(candidates/scale[:,None,None]).unflatten(-1,(-1,width))
    ob=(y/scale[:,None]).unflatten(-1,(-1,width))[:,None]
    d=x-ob
    mu=x.mean(1,keepdim=True)
    def log(v):
        return v.clamp(1e-7,1e6).log()/8.
    def ac(v):
        return (v[...,1:]*v[...,:-1].conj()).mean(-1)/power(v).clamp_min(1e-8)
    proj=(d*ob.conj()).mean(-1)
    px=power(x).clamp_min(1e-8)
    ac_diff=ac(x)-ac(ob)
    return torch.stack((log(px),log(power(d)),log(power(x-mu)),log(power(ob)).expand_as(px),
                        proj.real.clamp(-3,3),proj.imag.clamp(-3,3),ac_diff.real,ac_diff.imag,
                        (x.abs()-ob.abs()).abs().mean(-1).clamp_max(3),
                        x.abs().mean(-1).clamp_max(3),
                        log(x.abs().amax(-1).square()/px),
                        log(power(x[...,2:]-2*x[...,1:-1]+x[...,:-2]))),dim=2)

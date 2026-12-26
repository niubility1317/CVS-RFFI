"""A source-fitted conditional Wiener correction in a packet-local carrier frame."""
import torch
from torch import nn
from panel import COVARIANCE_ARMS as KEYS
from band_repair import rms
from ramp_field import reference_rotation
from iq_inverse import delay

PARENT = "BTL1"
RANK = 64
# Error against the clean waveform vs. random error from independent noise pairs.
CONFIG = dict(zip(KEYS,((False,False),(False,True),(True,False),(True,True)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Only one shared fit")
    return KEYS


def coordinates(x, pilot):
    v = x/rms(x)
    slope = reference_rotation(v,pilot.expand_as(v))
    c = (pilot*(v*slope).conj()).mean(1,True)
    phase = torch.where(c.abs()>1.e-7,c/c.abs().clamp_min(1.e-7),torch.ones_like(c))
    rotation = phase*slope
    return v*rotation,rotation


def bins(y,z):
    # Missing tail is masked in both numerator and denominator.
    def unexplained(v,u):
        return 1.-((v*u.conj()).mean(1).abs()/(rms(v)*rms(u)).flatten()).square().clamp(0,1)
    m = delay(torch.ones_like(y.real),-24)
    gap = torch.minimum(unexplained(y,z),unexplained(delay(y,-24),z*m))
    return (gap[:,None]>gap.new_tensor([.01,.06,.2])).sum(1)


def signal_basis(x):
    # Only aggregates are deployed. The starting eigenvector is a power-iteration
    # estimate of the leading clean uncentered mode.
    v = x/rms(x)
    t = v[0:1]
    for _ in range(5):
        t = (t @ v.mH) @ v
        t = t/rms(t)
    for _ in range(2):
        u,_ = coordinates(x,t)
        t = u.mean(0,True)
        t = t/rms(t)
    u,_ = coordinates(x,t)
    mu = u.mean(0,True)
    h = u-mu
    # Randomized subspace iteration. No signal-length dependent rank or learned samples.
    rng = torch.Generator(device=x.device).manual_seed(2026122612)
    v = torch.randn((x.size(1),RANK+16),dtype=x.dtype,device=x.device,generator=rng)
    for _ in range(3):
        v = torch.linalg.qr(h.mH @ (h @ v),mode="reduced").Q
    a = h @ v
    small = a.mH @ a
    basis = v @ torch.linalg.eigh(small).eigenvectors[:,-RANK:]
    feature = h @ basis
    return t,mu,basis,feature.mH @ feature/len(h)


def noise_moments(z,x,levels):
    # Both draws are encoded independently. Pair weights sum to one per draw.
    if len(z)%2 or z.shape!=x.shape or len(z)!=len(levels):
        raise ValueError("Unpaired source observations")
    a,b = z.chunk(2)
    noise = (a-b)/(2**.5)
    error = z-x
    out = []
    counts = torch.bincount(levels,minlength=4)
    for i in range(4):
        mask = levels==i
        wa,wb = mask.chunk(2)
        w = wa.float()+wb.float()
        out.append(torch.stack((error.mH @ (error*mask[:,None]),noise.mH @ (noise*w[:,None]))))
    return counts,torch.stack(out)


def solve(signal,counts,moments,key):
    paired,conditional = CONFIG[key]
    error = moments[:,int(paired)]
    if int(counts.sum())==0:
        raise ValueError("No source pairs")
    pooled = error.sum(0)/counts.sum()
    # Pool 128 pseudo-observations for sparse bins, including unoccupied ones.
    cov = ((error+128*pooled)/(counts[:,None,None]+128) if conditional
           else pooled.expand(4,-1,-1))
    floor = .01*signal.diagonal().real.mean().clamp_min(1.e-7)
    weight = torch.linalg.solve(signal+cov+floor*torch.eye(RANK,device=signal.device),cov)
    if not weight.isfinite().all():
        raise ValueError("Invalid Wiener system")
    return weight.to(torch.complex64)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in CONFIG or n not in (256,8192):
            raise ValueError("Wrong model or sample length")
        self.key,self.n = key,n
        self.backbone = backbone.eval().requires_grad_(False)
        self.register_buffer("pilot",torch.zeros(1,n,dtype=torch.complex64))
        self.register_buffer("mu",torch.zeros(1,n,dtype=torch.complex64))
        self.register_buffer("basis",torch.zeros(n,RANK,dtype=torch.complex64))
        self.weight = nn.Parameter(torch.zeros(4,RANK,RANK,2),requires_grad=False)

    def encode(self,y,z):
        u,rot = coordinates(z,self.pilot)
        return z,rot,(u-self.mu) @ self.basis,bins(y,z)

    def synthesize(self,encoded):
        z,rot,h,ix = encoded
        weight = torch.view_as_complex(self.weight)[ix]
        # The local CPU complex batched GEMV can corrupt the second packet when
        # running on two threads. Contract over the input coordinate explicitly.
        if h.device.type=="cpu":
            removed = (h[:,:,None]*weight).sum(1)
        else:
            removed = (h[:,None,:] @ weight).squeeze(1)
        change = -(removed @ self.basis.mH)*rot.conj()
        unit = z/rms(z)
        change = change-unit*(unit.conj()*change).mean(1,True)
        return z+rms(z)*change*(.02/rms(change)).clamp_max(1.)

    def forward(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.shape[1]!=self.n:
            raise ValueError("Wrong complex IQ")
        return self.synthesize(self.encode(y,self.backbone(y)))


def grouped(models,y):
    first = next(iter(models.values()))
    if any(k!=m.key for k,m in models.items()):
        raise ValueError("Wrong Wiener weights")
    encoded = first.encode(y,first.backbone(y))
    return {k:m.synthesize(encoded) for k,m in models.items()}

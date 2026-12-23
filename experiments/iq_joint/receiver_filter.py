"""A packet-conditioned complex FIR on the restored IQ and coherent raw residual."""
import torch
from torch import nn
from torch.nn import functional as F
from band_repair import rms, align
from iq_inverse import delay
from ramp_field import match, reference_rotation
from panel import RECEIVER_FILTER_ARMS as KEYS

PARENT = "BTL1"
CONFIG = {KEYS[0]:False,KEYS[1]:True}
LAGS = (-4,-3,-2,-1,0,1,2,3,4)
FIELDS = ("loss","wave","twin","clean","guide","protect","step_rms","grad")


def group_keys(g):
    if g!=0:
        raise ValueError("One joint prediction")
    return KEYS


def perturb(y,z,rng):
    # A source-only change of receiver response at the final filter inputs.
    # Each simulated pair shares an FIR, image leakage and response switch.
    if len(y)!=52 or z.shape!=y.shape:
        raise ValueError("Expected 24 noise pairs followed by 4 clean packets")
    taps = torch.randn(28,4,device=y.device,dtype=y.dtype,generator=rng)
    taps *= taps.real.new_tensor([.075,.055,.04,.025])
    taps *= (torch.rand(28,1,device=y.device,generator=rng)<.75)
    a,b,c,d = torch.cat((taps[:24],taps),0).split(1,dim=1)
    def shift(x):
        return x+a*delay(x,1)+b*delay(x,-1)+c*delay(x,3)+d*x.conj()
    return shift(y),shift(z)


def coherent(y,u):
    # Evaluate both onset hypotheses on each burst. No use of scene flags.
    v = y/rms(y)
    both = torch.cat((v,delay(v,-24)),0)
    ref = u.repeat(2,1)
    rotated = both*reference_rotation(both,ref)
    a,b = align(rotated,ref).chunk(2)
    def coherence(x):
        return (x*u.conj()).mean(1,True).abs()/rms(x)
    ca,cb = coherence(a),coherence(b)
    # Zero padding is missing evidence, not a measured tail.
    residual = torch.where(cb>ca,torch.where(delay(torch.ones_like(b.real),-24)>0,b-u,0.),a-u)
    return residual*torch.maximum(ca,cb)


def features(u,r):
    # Joint second moments over time and over frequency. All phases are relative.
    def pool(a,b):
        cross = a*b.conj()
        m = torch.stack((a.abs().square(),b.abs().square(),cross.real,cross.imag),1)
        m = m.reshape(len(u),4,32,-1).mean(3)
        return torch.asinh(4*m)
    s = torch.fft.fft(torch.stack((u,r),1),norm="ortho")
    return torch.cat((pool(u,r),pool(s[:,0],s[:,1]),pool(u,delay(u,1)),pool(r,delay(r,1))),1)


class Filter(nn.Module):
    def __init__(self):
        super().__init__()
        self.law = nn.Sequential(nn.Conv1d(16,48,3,padding=1),nn.SiLU(),
                 nn.Conv1d(48,64,3,padding=1,stride=2),nn.SiLU(),
                 nn.Conv1d(64,64,3,padding=1,stride=2),nn.SiLU(),
                 nn.Flatten(),nn.Linear(512,96),nn.SiLU(),nn.Linear(96,4*len(LAGS)))
        nn.init.zeros_(self.law[-1].weight)
        nn.init.zeros_(self.law[-1].bias)

    def forward(self,y,z):
        scale = rms(z)
        u = z/scale
        r = coherent(y,u)
        k = self.law(features(u,r)).reshape(len(z),2,len(LAGS),2)
        h = .035*torch.view_as_complex(k.tanh().contiguous())
        def fir(x,coeff):
            taps = torch.stack([delay(x,lag) for lag in LAGS],1)
            return (taps*coeff.unsqueeze(-1)).sum(1)
        delta = fir(u,h[:,0])+fir(r,h[:,1])
        delta = delta-u*(delta*u.conj()).mean(1,True)
        return z+scale*delta*(.10/rms(delta)).clamp_max(1.)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.augmented = CONFIG[key]
        self.field = Filter()

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Expected native single-packet IQ")
        return self.field(y,self.backbone(y))


@torch.no_grad()
def grouped(models,y):
    z = next(iter(models.values())).backbone(y)
    return {k:m.field(y,z) for k,m in models.items()}


def objective(net,y,z,x,teacher,original,reader,rng):
    a,b = perturb(y,z,rng) if net.augmented else (y,z)
    out = net.field(a,b)
    target = x/rms(x)
    w = match(out/rms(out),target,b)
    error = (w-target).abs().square().mean(1)
    wave,clean = error.mean(),error[-4:].mean()
    first,second = w[:48].chunk(2)
    twin = (first-second).abs().square().mean()
    step = rms(out-b)/rms(b)
    scores = reader(out)
    cert,label = teacher.softmax(1).max(1)
    guide = (cert.square()*F.kl_div((scores/2).log_softmax(1),(teacher/2).softmax(1),
                                   reduction="none").sum(1)*4).mean()
    mask = F.one_hot(label,scores.size(1)).bool()
    def margin(t):
        return t.gather(1,label[:,None]).flatten()-t.masked_fill(mask,-torch.inf).amax(1)
    # Compare with the unperturbed reference for both matched fits.
    protect = (cert.square()*F.softplus(margin(original).clamp(.5,2.)-margin(scores))).mean()
    loss = wave+.5*clean+.25*twin+.5*step.square().mean()+.03*guide+.04*protect
    return loss,torch.stack((loss,wave,twin,clean,guide,protect,step.mean())).detach()

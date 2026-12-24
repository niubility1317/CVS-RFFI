"""Source-learned completion of the missing observation edge and support-aware fidelity."""
import torch
import cross_equalizer as base
from cross_equalizer import grouped, rms
from panel import EDGE_COMPLETION_ARMS as KEYS

CONFIG = dict(zip(KEYS,((True,False),(False,True),(True,True)),strict=True))
FIELDS = (*base.FIELDS[:-1],"support_penalty","grad")


def group_keys(g):
    if g not in range(len(KEYS)):
        raise ValueError("Unknown completion arm")
    return KEYS[g:g+1]


@torch.no_grad()
def ridge(clean):
    if clean.ndim!=2 or clean.size(1)!=256 or not clean.is_complex():
        raise ValueError("Expected 256-sample native suffixes")
    x = clean.to(torch.complex128)
    prefix,tail = x[:,:232],x[:,232:]
    gram = prefix.mH@prefix
    lam = .01*gram.diagonal().real.mean()
    w = torch.linalg.solve(gram+lam*torch.eye(232,dtype=x.dtype,device=x.device),prefix.mH@tail)
    if not torch.isfinite(w).all():
        raise FloatingPointError("Invalid tail regression")
    return w.to(torch.complex64)


class Recovery(base.Recovery):
    def __init__(self,key,n):
        super().__init__(base.KEYS[3],n)
        self.key = key
        self.complete,self.protect = CONFIG[key]
        if self.complete:
            self.register_buffer("map_tail",torch.zeros(232,24,dtype=torch.complex64))

    def extend(self,y):
        if not self.complete:
            return base.advance(y)
        # After advancing by 24, the observed prefix ends at y[-1].
        # The missing suffix is synthesized only from this packet's visible part.
        return torch.cat((y[:,24:],y[:,-232:]@self.map_tail),1)

    def equalize(self,y,op):
        return base.equalize(y,op,self.extend)


def support_penalty(out,y,s,kind):
    # Allow one complex response per packet. Exclude the 24 unavailable ground
    # samples only on shifted examples, and never constrain a fabricated target.
    lag = (kind==2)[:,None]
    signal = torch.where(lag,base.delay(s,-24),s)
    mask = (~lag)|(torch.arange(y.size(1),device=y.device)<y.size(1)-24)
    samples = out*mask
    gain = (signal*samples.conj()).sum(1,True)/samples.abs().square().sum(1,True).clamp_min(1.e-8)
    residual = (signal-gain*samples).abs().square().sum(1)
    scale = (y-s).abs().square().sum(1)+.01*s.abs().square().sum(1)
    return .08*(residual/scale.clamp_min(1.e-8))[kind!=0].mean()


def objective(net,y,s,x,kind,reader,progress):
    term = support_penalty if net.protect else lambda out,*args:out.real.new_zeros(())
    return base.objective(net,y,s,x,kind,reader,progress,penalty=term)

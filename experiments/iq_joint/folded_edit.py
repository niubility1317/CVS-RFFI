"""Packet-local, signed singular-mode edits on consecutive training sequences."""
import torch
from torch import nn
import frame_guard as base
from frame_guard import PARENT, grouped, rms, wave_error
from frame_phase import innovation
from cycle_field import PERIOD
from panel import FOLDED_EDIT_ARMS as KEYS

CONFIG = dict(zip(KEYS,base.CONFIG.values(),strict=True))


def group_keys(i):
    if i not in range(len(KEYS)):
        raise ValueError("Invalid folded study group")
    return (KEYS[i],)


def product(a,b):
    if a.device.type=="cpu":
        # Small complex batch products can differ from single-record BLAS.
        return (a.unsqueeze(-1)*b.unsqueeze(-3)).sum(-2)
    return torch.bmm(a,b)


class SpectralEdit(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(10,64),nn.SiLU(),nn.Linear(64,64),nn.SiLU(),
                                 nn.Linear(64,32),nn.SiLU(),nn.Linear(32,4))
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def block(self,x,e,p):
        a,r = [t.reshape(len(t),-1,p) for t in (x,e)]
        gram = product(a,a.mH)/p
        value,basis = torch.linalg.eigh(gram)
        power = value.clamp_min(0.)
        share = power/power.sum(1,True).clamp_min(1.e-8)
        floor = power.median(1,True).values
        # The response depends on eigenvalues and scalar packet statistics.
        # Repeated eigenvalues receive identical gains for every possible basis.
        cross = (x.conj()*e).mean(1,True)
        extra = (share[:,-1:],share[:,-2:-1],(floor+.0001).log()*.1,
                 e.abs().square().mean(1,True).log1p(),cross.real,cross.imag)
        code = torch.stack((share,share.sqrt(),(power+.0001).log()*.1,
                            power/(power+floor+.0001),*(t.expand_as(share) for t in extra)),2)
        g = self.net(code).tanh().reshape(len(a),a.size(1),2,2)
        gain = torch.view_as_complex(g.contiguous())
        modes = product(basis.mH,torch.cat((a,r),2))
        left,right = modes.split(p,dim=2)
        delta = gain[:,:,0:1]*left+gain[:,:,1:2]*right
        return product(basis,delta).flatten(1)

    def forward(self,u,e):
        n = u.size(1)
        p = PERIOD[n]
        k = n//p*p
        first = self.block(u[:,:k],e[:,:k],p)
        if k==n:
            return first
        last = self.block(u[:,-k:],e[:,-k:],p)
        d = n-k
        return torch.cat((first[:,:d],.5*(first[:,d:]+last[:,:-d]),last[:,-d:]),1)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in CONFIG or n not in PERIOD:
            raise ValueError("Unknown model or packet length")
        self.key,self.n = key,n
        self.backbone = backbone.eval().requires_grad_(False)
        self.frames = SpectralEdit()

    def correct(self,y,z):
        u = z/rms(z)
        d = self.frames(u,innovation(y,u))
        d = d-u*(u.conj()*d).mean(1,True)
        return z+rms(z)*d*(.08/rms(d)).clamp_max(1.)

    def forward(self,y):
        if y.dtype!=torch.complex64 or y.ndim!=2 or y.size(1)!=self.n:
            raise ValueError("Expected a native complex IQ packet in each row")
        return self.correct(y,self.backbone(y))


def objective(k,*args):
    return base.objective(base.KEYS[KEYS.index(k)],*args)

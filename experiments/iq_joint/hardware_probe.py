"""Single-packet projection of antithetic bias onto hardware distortion terms."""
import torch
from torch import nn
from odd_probe import PERIOD,probe,tangent,rms,directions,PARENT,SEED
from panel import HARDWARE_PROBE_ARMS as KEYS

CONFIG = dict(zip(KEYS,(("parallel",),("residual",),("retain_repeated",),("protect_repeated",)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Single matched hardware probe bank")
    return KEYS


def span(z):
    u = z/rms(z)
    left = torch.cat((torch.zeros_like(u[:,:1]),u[:,:-1]),1)
    right = torch.cat((u[:,1:],torch.zeros_like(u[:,:1])),1)
    e = u.abs().square().clamp_max(5.)
    mem = left.abs().square().clamp_max(5.)
    post = right.abs().square().clamp_max(5.)
    terms = torch.stack((u*e,u*e.square(),left*mem,right*post,u*mem,u*post,
                         u.conj(),left.conj(),right.conj(),u.conj()*e),1)
    terms = terms-u[:,None]*(terms*u[:,None].conj()).mean(2,True)
    return terms/rms(terms).clamp_min(.05)


def project(phi,delta,mask):
    # Ridge fit on the selected cycles; apply to the complete packet.
    weighted = phi.conj()*mask
    n = mask.sum()
    if phi.device.type=="cpu":
        gram = (weighted[:,:,None]*phi[:,None]).sum(3)/n
    else:
        gram = torch.bmm(weighted,phi.transpose(1,2))/n
    rhs = (weighted*delta[:,None]).sum(2)/n
    ridge = torch.eye(phi.size(1),dtype=phi.dtype,device=phi.device)*.025
    coeff = torch.linalg.solve(gram+ridge,rhs[:,:,None])
    return (coeff*phi).sum(1)


def split(z,d):
    n = z.size(1)
    phi = span(z)
    cycles = torch.arange(n,device=z.device)//PERIOD[n]
    even = (cycles%2==0).float()
    first,second = project(phi,d,even),project(phi,d,1.-even)
    a = project(phi,d,torch.ones_like(even))
    repeat = (2*(first*second.conj()).real.mean(1,True)/
              (rms(first).square()+rms(second).square()+1.e-10)).clamp(0.,1.)
    return a,d-a,repeat


def evaluate(measured,keys):
    z,_,_,relative,raw,_ = measured
    d = tangent(z,raw,False)
    a,b,r = split(z,d)
    steps = dict(zip(KEYS,(a,b,b+r*a,b+(1.-r)*a),strict=True))
    shrink = relative.square()/(relative.square()+.04**2)
    return {k:z+rms(z)*shrink*steps[k]/(1.+(rms(steps[k])/.04).square()).sqrt() for k in keys}


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        if key not in KEYS or n not in PERIOD:
            raise ValueError("Invalid hardware recovery key")
        self.key,self.n,self.backbone = key,n,backbone
        self.register_buffer("vectors",directions(n))

    def forward(self,y):
        return evaluate(probe(self.backbone,y,self.vectors),(self.key,))[self.key]


@torch.no_grad()
def grouped(models,y):
    m = next(iter(models.values()))
    return evaluate(probe(m.backbone,y,m.vectors),tuple(models))

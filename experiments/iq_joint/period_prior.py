"""Single-packet Wiener filtering along samples of a period, with temporal protection."""
import torch
from torch import nn
from torch.nn import functional as F
from band_repair import rms
from cycle_field import PERIOD
from folded_edit import product
from panel import PERIOD_PRIOR_ARMS as KEYS
from svd_front import Calibrator, decompose, PARENT, SEED

POWER_RUN = "20261227-phase1-iq-svdfront-wisig-lora-m8-r01"
STEPS = 0
CONFIG = dict(zip(KEYS,((False,1.),(True,1.),(False,.5),(True,.5)),strict=True))


def group_keys(i):
    if i!=0:
        raise ValueError("Only one source moment fit")
    return KEYS


class Prior(nn.Module):
    def __init__(self,n):
        super().__init__()
        self.n = n
        self.p = PERIOD[n]
        self.power = Calibrator().power
        for name,k in (("cycle",self.p),("end",n%self.p)):
            self.register_buffer(name+"_basis",torch.eye(k,dtype=torch.complex64))
            self.register_buffer(name+"_variance",torch.ones(k))

    @torch.no_grad()
    def set_moment(self,name,moment):
        k = getattr(self,name+"_variance").numel()
        if not k or moment.shape!=(k,k) or not moment.isfinite().all():
            raise ValueError("Unexpected source covariance")
        trace = moment.diagonal().real.mean()
        if trace<=0:
            raise ValueError("Empty source covariance")
        d,u = torch.linalg.eigh((moment/trace).cpu().to(torch.complex128))
        getattr(self,name+"_variance").copy_(d.clamp_min(1.e-9))
        getattr(self,name+"_basis").copy_(u)
        return [int((d.cumsum(0)>f*d.sum()).sum()) for f in (.01,.001)]

    def estimate(self,y):
        width = self.n//self.p*self.p
        _,_,_,context = decompose(y[:,:width]/rms(y),self.p)
        return (-F.softplus(4.+self.power(context))).exp()

    def apply_prior(self,x,var,name,protect):
        u = getattr(self,name+"_basis")
        d = getattr(self,name+"_variance")[None]
        t = var/(1.-var).clamp_min(1.e-5)
        g = d/(d+t)
        coeff = x@u
        plain = g[:,None]*coeff
        z = plain@u.mH
        if not protect or x.size(1)==1:
            return z,z,g
        n = x.size(1)
        gram = product(z,z.mH)
        energy = gram.diagonal(dim1=1,dim2=2).real.sum(1).clamp_min(1.e-10)
        gram = gram/energy[:,None,None]
        extra = product(gram,coeff)*(d/(d+t/n)-g)[:,None]
        return z,z+extra@u.mH,g


def outputs(y,calibrator,keys):
    if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=calibrator.n:
        raise ValueError("Wrong native complex packet")
    p = calibrator.p
    width = y.size(1)//p*p
    variance = calibrator.estimate(y)
    protect = any(CONFIG[k][0] for k in keys)
    a,b,weight = calibrator.apply_prior(y[:,:width].reshape(len(y),-1,p),variance,"cycle",protect)
    waves = (a.flatten(1),b.flatten(1))
    if width!=y.size(1):
        tail,_,_ = calibrator.apply_prior(y[:,None,width:],variance,"end",False)
        waves = tuple(torch.cat((w,tail[:,0]),1) for w in waves)
    return {k:torch.lerp(y,waves[int(CONFIG[k][0])],CONFIG[k][1]) for k in keys},variance,weight


class Recovery(nn.Module):
    def __init__(self,key,backbone,n,calibrator=None):
        super().__init__()
        if key not in KEYS or n not in PERIOD:
            raise ValueError("Unexpected period prior")
        self.key,self.n,self.backbone = key,n,backbone
        self.calibrator = Prior(n) if calibrator is None else calibrator

    def forward(self,y):
        inputs,_,_ = outputs(y,self.calibrator,(self.key,))
        return self.backbone(inputs[self.key])


@torch.no_grad()
def grouped(models,y):
    model = next(iter(models.values()))
    inputs,_,_ = outputs(y,model.calibrator,tuple(models))
    return {k:model.backbone(t) for k,t in inputs.items()}

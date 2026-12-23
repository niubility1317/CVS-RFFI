"""A source-only margin projection for a frozen four-stage IQ restorer."""
import torch
from torch import nn

from band_repair import rms
from panel import MARGIN_GAIN_ARMS as KEYS

PARENT = "BTL1"
# Quadrature directions, packet statistics, paired-noise penalty.
PLANS = tuple((quad,local,pair) for quad in (False,True)
              for local in (False,True) for pair in (0.,.5))
CONFIG = dict(zip(KEYS,PLANS,strict=True))
WIDTH = 10


def group_keys(g):
    if g!=0:
        raise ValueError("Only one BTL1 parent")
    return KEYS


def components(obs,tc,anchor,z):
    directions = torch.stack((tc-obs,anchor-tc,z-anchor),1)
    u = z/rms(z)
    t = directions/rms(z)[:,None]
    # Remove scale and constant phase changes. Respect small existing edits.
    t = t-u[:,None]*(t*u[:,None].conj()).mean(-1,keepdim=True)
    level = rms(t)
    h = t/level
    c = (h[:,[0,0,1]].conj()*h[:,[1,2,2]]).mean(-1)
    x = torch.cat((torch.ones_like(level[:,0]),level.squeeze(-1).log()*.2,c.real,c.imag),1)
    dirs = directions.new_tensor(.02).real/level.clamp_min(.02)*t*rms(z)[:,None]
    return z,torch.cat((dirs,1j*dirs),1),x


def parts(net,y):
    data = net.prefix(y)
    z = net.finish(y,data)[0]
    return components(data["base"],data["tc"],data[net.cut],z)


class MarginGain(nn.Module):
    def __init__(self,k,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = k,backbone,n
        quad,local,_ = CONFIG[k]
        self.coeff = nn.Parameter(torch.zeros(6 if quad else 3,WIDTH if local else 1),
                                  requires_grad=False)

    def correct(self,data):
        z,d,x = data
        gains = .5*torch.tanh(2*(x[:,:self.coeff.shape[1]]@self.coeff.T))
        step = (gains[:,:,None]*d[:,:gains.shape[1]]).sum(1)
        return z+step*(.015*rms(z)/rms(step)).clamp_max(1.)

    def forward(self,y):
        if y.ndim!=2 or y.size(1)!=self.n or y.dtype!=torch.complex64:
            raise ValueError("Expected native IQ")
        return self.correct(parts(self.backbone,y))


@torch.no_grad()
def grouped(models,y):
    first = next(iter(models.values()))
    if any(k!=m.key for k,m in models.items()):
        raise ValueError("Mismatched response")
    data = parts(first.backbone,y)
    return {k:m.correct(data) for k,m in models.items()}


def observations(data,clean_scores,forward,*,plain=False):
    # The only differentiated quantity is the frozen reader margin wrt source IQ.
    z,d,x = data
    signal = z.detach().requires_grad_(True)
    scores = forward(signal)
    confidence,label = clean_scores.softmax(1).max(1)
    rival = scores.detach().scatter(1,label[:,None],-torch.inf).argmax(1)
    margin = (scores.gather(1,label[:,None])-scores.gather(1,rival[:,None])).flatten()
    grad, = torch.autograd.grad(margin.sum(),signal)
    jac = (grad[:,None].conj()*d).real.sum(-1)
    m = margin.detach()
    trust = confidence*(confidence>=.90)
    if plain:
        # Keep native clean outputs stable, including low-confidence examples.
        weight = torch.full_like(m,3.)
        target = torch.zeros_like(m)
    else:
        weight = .1+trust*(.3+torch.exp(-m.abs()/2.))
        target = trust*(1.-m).clamp(0.,1.5)
    return torch.cat((x,jac,weight[:,None],target[:,None]),1).detach()


def solve(obs,plan):
    quad,local,pair = plan
    if obs.ndim!=3 or obs.shape[1:]!=(3900,WIDTH+8) or not obs.isfinite().all():
        raise ValueError("Incomplete source margin bank")
    n,p = (6 if quad else 3),(WIDTH if local else 1)
    a = obs.double()
    x,jac = a[:,:,:p],a[:,:,WIDTH:WIDTH+n]
    design = (jac[:,:,:,None]*x[:,:,None,:]).flatten(2)
    target = a[:,:,-1:]
    w = a[:,:,-2:-1].sqrt()
    both = torch.cat((design,target),2)
    scaled = (both*w).flatten(0,1)
    gram = scaled.T@scaled
    if pair:
        diff = (both[:,:1800]-both[:,1800:3600]).flatten(0,1)
        gram.addmm_(diff.T,diff,alpha=pair)
    lhs = gram[:-1,:-1]
    ridge = .04*lhs.diagonal()+len(scaled)*.002
    coef = torch.linalg.solve(lhs+torch.diag(ridge),gram[:-1,-1]).reshape(n,p)
    if not torch.isfinite(coef).all():
        raise FloatingPointError("Nonfinite margin gain")
    return coef.float().cpu()

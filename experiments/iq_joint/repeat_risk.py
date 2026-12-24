"""Learn separate repeatable and noise-varying edits in a native IQ recovery map."""
import torch
from torch import nn
from band_repair import rms
from cycle_field import parts
from receiver_filter import coherent
from panel import REPEAT_RISK_ARMS as KEYS

PARENT = "BTL1"
BINS,TERMS,FEATURES = 8,4,8
SHAPE = (2,BINS,TERMS,2,FEATURES)
COUNT = 2*BINS*TERMS*2*FEATURES
CONFIG = dict(zip(KEYS,("point","repeatable","fluctuation","both"),strict=True))


def group_keys(g):
    if g!=0:
        raise ValueError("One paired source calibration")
    return KEYS


def describe(stages):
    y,obs,tc,anchor,z = stages
    if (z.ndim!=2 or z.dtype!=torch.complex64 or z.size(1) not in (256,8192)
            or any(t.shape!=z.shape for t in stages)):
        raise ValueError("Invalid native stage outputs")
    scale = rms(z)
    u = z/scale
    d = torch.stack(((tc-obs)/scale,(anchor-tc)/scale,(z-anchor)/scale,coherent(y,u)),1)
    d = d-u[:,None]*(d*u[:,None].conj()).mean(-1,True)
    stack = torch.cat((u[:,None],d),1)
    tf = torch.stack((stack,torch.fft.fft(stack,norm="ortho")),1)
    tf = tf.reshape(len(y),2,1+TERMS,BINS,-1).transpose(2,3)
    anchor,edits = tf[:,:,:,0],tf[:,:,:,1:]
    power = anchor.abs().square().mean(-1)
    energy = edits.abs().square().mean(-1)
    context = energy/(energy+power[...,None]+.002)
    dot = (edits[:,:,:,-1]*anchor.conj()).mean(-1)/(energy[:,:,:,-1]*power+.0001).sqrt()
    x = torch.cat((torch.ones_like(power[...,None]),torch.log1p(power[...,None]),
                   context,dot.real[...,None],dot.imag[...,None]),-1)
    unit = edits*(.03/(energy[...,None]+.03**2).sqrt())
    return z,unit,x


def render(z,unit,weights):
    components = (unit*torch.view_as_complex(weights.contiguous())[...,None]).sum(-2).flatten(2)
    change = components[:,0]+torch.fft.ifft(components[:,1],norm="ortho")
    u = z/rms(z)
    change = change-u*(change*u.conj()).mean(1,True)
    bounded = change/(1.+change.abs().square().mean(1,True)/.04**2).sqrt()
    return z+rms(z)*bounded


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.mode = CONFIG[key]
        self.coeff = nn.Parameter(torch.zeros(SHAPE),requires_grad=False)

    def apply_edit(self,data):
        z,unit,x = data
        w = (x[:,:,:,None,None,:]*self.coeff[None]).sum(-1)
        return render(z,unit,w)

    def forward(self,y):
        if y.dtype!=torch.complex64 or y.ndim!=2 or y.size(1)!=self.n:
            raise ValueError("Expected native complex IQ")
        return self.apply_edit(describe(parts(self.backbone,y)))


@torch.no_grad()
def grouped(models,y):
    data = describe(parts(next(iter(models.values())).backbone,y))
    return {k:m.apply_edit(data) for k,m in models.items()}


def design(data,clean,reader,plain):
    z,unit,x = data
    w = torch.zeros((len(z),*SHAPE[:-1]),device=z.device,requires_grad=True)
    logits = reader(render(z,unit,w))
    confidence,label = clean.softmax(1).max(1)
    rival = logits.detach().scatter(1,label[:,None],-torch.inf).argmax(1)
    margin = (logits.gather(1,label[:,None])-logits.gather(1,rival[:,None])).flatten()
    gradient, = torch.autograd.grad(margin.sum(),w)
    jac = (gradient[...,None]*x[:,:,:,None,None,:]).flatten(1)
    trusted = confidence*(confidence>=.9)
    target = trusted*(1.-margin.detach()).clamp(0.,1.5)
    weight = .1+trusted
    if plain:
        target,weight = torch.zeros_like(target),torch.full_like(weight,3.)
    return torch.cat((jac,target[:,None],weight[:,None]),1).detach()


def moments(obs):
    if obs.shape!=(3900,COUNT+2) or not torch.isfinite(obs).all() or (obs[:,-1]<=0).any():
        raise ValueError("Invalid source design")
    if not torch.equal(obs[:1800,-1],obs[1800:3600,-1]) or obs[3600:,-2].abs().max()>0:
        raise ValueError("Expected matched teacher confidence and zero clean targets")
    a = obs.double()
    scaled = a[:,:-1]*a[:,-1:].sqrt()
    first,last,plain = scaled.split((1800,1800,300))
    def gram(z):
        return z.T@z
    def blank(v):
        return torch.cat((v[:,:-1],torch.zeros_like(v[:,-1:])),1)
    # Pair mean and half difference have equal weight in pointwise regression.
    center = .5*(first+last)
    diff = .5*(first-last)
    quiet = gram(plain)
    mean_gram,delta_gram = 2*gram(center),2*gram(diff)
    point = mean_gram+delta_gram+quiet
    # Predict the shortfall under an independent noise realization; penalize
    # changes in predicted response between the two observations.
    repeat = gram(torch.cat((first[:,:-1],last[:,-1:]),1))
    repeat += gram(torch.cat((last[:,:-1],first[:,-1:]),1))
    repeat += 2*gram(blank(diff))+quiet
    # Only paired differences drive the fluctuating branch. Suppress its DC response.
    variable = delta_gram+2*gram(blank(center))+quiet
    return torch.stack((point,repeat,variable))


def solve(grams,rows):
    if grams.shape!=(3,COUNT+1,COUNT+1) or rows<=0 or rows%3900:
        raise ValueError("Wrong normal equations")
    lhs,rhs = grams[:,:-1,:-1],grams[:,:-1,-1:]
    ridge = .04*lhs.diagonal(dim1=1,dim2=2)+.002*rows
    # The positive ridge makes each normal equation strictly positive definite.
    factors = torch.linalg.cholesky(lhs+torch.diag_embed(ridge))
    weights = torch.cholesky_solve(rhs.contiguous(),factors).reshape(3,*SHAPE).float()
    if not torch.isfinite(weights).all():
        raise FloatingPointError("Nonfinite sensitivity fit")
    a,b,c = weights.unbind()
    return dict(zip(KEYS,(a,b,c,b+c),strict=True))

"""Cross-receiver dispersion of local complex IQ corrections, one packet per estimate."""
import torch
from torch import nn
from band_repair import rms
from receiver_filter import coherent
from panel import FOLD_MASK_ARMS as KEYS

PARENT = "BTL1"
CONFIG = {KEYS[0]:False,KEYS[1]:True}
FOLDS,BINS,WIDTH = 5,16,6
COUNT = 2*BINS*2*WIDTH


def group_keys(group):
    if group!=0:
        raise ValueError("Single paired fit")
    return KEYS


def describe(y,z):
    u = z/rms(z)
    r = coherent(y,u)
    def domain(x):
        return torch.stack((x,torch.fft.fft(x,norm="ortho")),1).unflatten(-1,(BINS,-1))
    a,d = domain(u),domain(r)
    power,error = (t.abs().square().mean(-1) for t in (a,d))
    cr = (d*a.conj()).mean(-1)/(power*error+.0001).sqrt()
    context = (error.mean(-1,True).expand_as(error)+.001).log()*.25
    x = torch.stack((torch.ones_like(power),torch.log1p(power),
                     error/(error+power+.001),cr.real,cr.imag,context),-1)
    # Normalize the available innovation, never amplify it beyond unit gain.
    return z,d*(.05/rms(r).clamp_min(.05))[:,None,None,:],x


def apply_mask(data,weights):
    z,d,_ = data
    u = z/rms(z)
    components = (d*torch.view_as_complex(weights.contiguous()).unsqueeze(-1)).flatten(2)
    change = components[:,0]+torch.fft.ifft(components[:,1],norm="ortho")
    change = change-u*(change*u.conj()).mean(1,True)
    return z+rms(z)*change*(.035/rms(change)).clamp_max(1.)


def combine(votes,shrink):
    center = votes.mean(1)
    if not shrink:
        return center
    scatter = (votes-center[:,None]).square().sum(-1,True).mean(1).sqrt()
    size = center.square().sum(-1,True).sqrt().clamp_min(1.e-8)
    return center*(1.-scatter/size).clamp_min(0.)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.shrink = CONFIG[key]
        self.coeff = nn.Parameter(torch.zeros(FOLDS,2,BINS,2,WIDTH),requires_grad=False)

    def votes(self,x):
        pred = (x[:,None,:,:,None,:]*self.coeff[None]).sum(-1)
        return .5*torch.tanh(2*pred)

    def estimate(self,data):
        return apply_mask(data,combine(self.votes(data[-1]),self.shrink))

    def forward(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=self.n:
            raise ValueError("Expected native single-packet IQ")
        return self.estimate(describe(y,self.backbone(y)))


@torch.no_grad()
def grouped(models,y):
    data = describe(y,next(iter(models.values())).backbone(y))
    return {k:model.estimate(data) for k,model in models.items()}


def measure(data,teacher,reader,plain):
    # Differentiate through the exact linear action at zero and the training reader.
    z,d,x = data
    weights = torch.zeros(len(z),2,BINS,2,device=z.device,requires_grad=True)
    scores = reader(apply_mask(data,weights))
    prob,label = teacher.softmax(1).max(1)
    rival = scores.detach().scatter(1,label[:,None],-torch.inf).argmax(1)
    margin = (scores.gather(1,label[:,None])-scores.gather(1,rival[:,None])).flatten()
    jac, = torch.autograd.grad(margin.sum(),weights)
    design = (jac[...,None]*x.unsqueeze(-2)).flatten(1)
    m = margin.detach()
    trust = prob*(prob>=.90)
    if plain:
        weight,target = torch.full_like(m,3.),torch.zeros_like(m)
    else:
        weight = .1+trust*(.3+torch.exp(-m.abs()/2.))
        target = trust*(1.-m).clamp(0.,1.5)
    return torch.cat((design,target[:,None],weight[:,None]),1).detach()


def moments(obs,rx):
    if (obs.shape!=(3900,COUNT+2) or rx.shape!=(300,) or
            not torch.equal(torch.bincount(rx),rx.new_full((FOLDS,),60))):
        raise ValueError("Expected 60 source packets per receiver in each shard")
    if not torch.isfinite(obs).all() or (obs[:,-1]<=0).any():
        raise ValueError("Invalid source sensitivities")
    both = obs[:,:-1].double()
    weighted = both*obs[:,-1:].double().sqrt()
    delta = both[:1800]-both[1800:3600]
    pair = rx.repeat_interleave(6)
    full = torch.cat((pair,pair,rx))
    def gram(d):
        return d.T@d
    return torch.stack([gram(weighted[full==j])+.5*gram(delta[pair==j]) for j in range(FOLDS)])


def solve(grams,n):
    if grams.shape!=(FOLDS,COUNT+1,COUNT+1) or n%FOLDS or n<=0:
        raise ValueError("Invalid receiver groups")
    rows = []
    for j in range(FOLDS):
        # Exclude the whole physical receiver, including both independent draws.
        g = grams[torch.arange(FOLDS,device=grams.device)!=j].sum(0)
        lhs = g[:-1,:-1]
        ridge = .04*lhs.diagonal()+n*(FOLDS-1)/FOLDS*.002
        c = torch.linalg.solve(lhs+torch.diag(ridge),g[:-1,-1])
        rows.append(c.view(2,BINS,2,WIDTH))
    weights = torch.stack(rows).float()
    if not weights.isfinite().all():
        raise FloatingPointError("Invalid held-receiver estimator")
    return weights

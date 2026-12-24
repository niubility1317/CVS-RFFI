"""Leave-one-RX-out complex waveform edits with cross-reader slope agreement."""
import torch
from torch import nn
from torch.nn import functional as F

from band_repair import rms
from cycle_field import PERIOD
from iq_inverse import delay
from receiver_filter import coherent
from panel import READER_TRANSFER_ARMS as KEYS

PARENT = "BTL1"
CONFIG = dict(zip(KEYS,((False,False),(False,True),(True,False),(True,True)),strict=True))
FOLDS,FEATURES,TERMS = 5,49,8
COUNT = TERMS*2*FEATURES


def group_keys(i):
    if i!=0:
        raise ValueError("The four paired outputs share one fit")
    return KEYS


def describe(y,z):
    if y.dtype!=torch.complex64 or y.shape!=z.shape or y.ndim!=2 or y.shape[1] not in PERIOD:
        raise ValueError("Invalid native observation")
    u = z/rms(z)
    r = coherent(y,u)
    n = y.size(1)
    # 8 time and 8 frequency bands. Do not use batch statistics.
    def local(t):
        return torch.stack((t,torch.fft.fft(t,norm="ortho")),1).reshape(len(y),16,-1)
    a,b = local(u),local(r)
    p,d = (t.abs().square().mean(-1) for t in (a,b))
    dot = (b*a.conj()).mean(-1).real/(p*d+.001).sqrt()
    density = ((d+.001)/(p+d+.001)).sqrt()
    context = torch.cat((torch.ones_like(p[:,:1]),torch.log1p(p),density,dot),1)
    period = PERIOD[n]
    envelope = u.abs().square().clamp_max(4.)
    short = F.avg_pool1d(envelope[:,None],9,1,4,count_include_pad=False).squeeze(1)
    neighbor = torch.stack((delay(u,period),delay(u,-period)),1)
    vectors = torch.stack((r,delay(u,1),delay(u,-1),neighbor.mean(1),
                           neighbor[:,0]-neighbor[:,1],u*envelope,u*short,
                           delay(r,1)-delay(r,-1)),1)
    # Remove complex gain that cannot distinguish these local effects.
    vectors = vectors-(vectors*u[:,None].conj()).mean(-1,True)*u[:,None]
    vectors = .04*vectors/rms(vectors).clamp_min(.08)
    return z,vectors,context


def edits(data,coeff):
    _,vectors,x = data
    values = (x@coeff.flatten(0,1).T).reshape(len(x),FOLDS,TERMS,2)
    return torch.bmm(torch.view_as_complex(values.contiguous()),vectors)


def render(z,change):
    # Linear at zero and bounded on unfamiliar hardware.
    return z+rms(z)*change/(1.+change.abs().square().mean(1,True)/.05**2).sqrt()


def combine(waves,shrink):
    center = waves.mean(1)
    if not shrink:
        return center
    # Jackknife variance is (K-1)/K times the sum of squared deviations.
    var = (FOLDS-1)*(waves-center[:,None]).abs().square().mean((1,2))[:,None]
    energy = center.abs().square().mean(1,True)
    return center*energy/(energy+var+1.e-12)


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.dual,self.shrink = CONFIG[key]
        self.coeff = nn.Parameter(torch.zeros(FOLDS,TERMS*2,FEATURES),requires_grad=False)

    def forward(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=self.n:
            raise ValueError("Expected native complex packet")
        data = describe(y,self.backbone(y))
        return render(data[0],combine(edits(data,self.coeff),self.shrink))


@torch.no_grad()
def grouped(models,y):
    data = describe(y,next(iter(models.values())).backbone(y))
    return {k:render(data[0],combine(edits(data,m.coeff),m.shrink)) for k,m in models.items()}


def slope(data,clean,reader,plain):
    z,basis,x = data
    delta = torch.zeros(len(z),TERMS,2,device=z.device,requires_grad=True)
    shift = (torch.view_as_complex(delta)[:,:,None]*basis).sum(1)
    scores = reader(render(z,shift))
    confidence,label = clean.softmax(1).max(1)
    rival = scores.detach().scatter(1,label[:,None],-torch.inf).argmax(1)
    margin = (scores.gather(1,label[:,None])-scores.gather(1,rival[:,None])).flatten()
    grad, = torch.autograd.grad(margin.sum(),delta)
    jac = (grad.flatten(1)[:,:,None]*x[:,None]).flatten(1)
    trust = confidence*(confidence>=.90)
    m = margin.detach()
    weight = .1+trust*(.3+torch.exp(-m.abs()/2.))
    target = trust*(1.-m).clamp(0.,1.5)
    if plain:
        target,weight = torch.zeros_like(m),torch.full_like(m,3.)
    return torch.cat((jac,target[:,None],weight[:,None]),1).detach()


def moments(obs,rx):
    if (obs.shape!=(3900,COUNT+2) or rx.shape!=(300,) or
            not torch.equal(torch.bincount(rx),rx.new_full((FOLDS,),60))):
        raise ValueError("Inconsistent physical RX group")
    if not torch.isfinite(obs).all() or (obs[:,-1]<=0).any():
        raise ValueError("Invalid source design")
    design = obs[:,:-1].double()
    weighted = design*obs[:,-1:].double().sqrt()
    paired = design[:1800]-design[1800:3600]
    rx_pair = rx.repeat_interleave(6)
    full = torch.cat((rx_pair,rx_pair,rx))
    def gram(x):
        return x.T@x
    return torch.stack([gram(weighted[full==j])+.5*gram(paired[rx_pair==j]) for j in range(FOLDS)])


def solve(grams,count):
    if grams.shape!=(FOLDS,COUNT+1,COUNT+1) or count<=0 or count%FOLDS:
        raise ValueError("Wrong normal equation or population")
    answers = []
    for j in range(FOLDS):
        g = grams[torch.arange(FOLDS,device=grams.device)!=j].sum(0)
        lhs = g[:-1,:-1]
        ridge = .04*lhs.diagonal()+.002*count*(FOLDS-1)/FOLDS
        ans = torch.linalg.solve(lhs+torch.diag(ridge),g[:-1,-1])
        answers.append(ans.reshape(TERMS*2,FEATURES))
    coeff = torch.stack(answers).float()
    if not coeff.isfinite().all():
        raise FloatingPointError("Nonfinite source fit")
    return coeff

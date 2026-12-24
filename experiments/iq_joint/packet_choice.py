"""Single-packet choice among co-registered waveform corrections. No reader in G."""
import torch
from torch import nn
from torch.nn import functional as F
import cycle_field
import receiver_filter
import fold_mask
import noise_bias
from band_repair import rms
from panel import PACKET_CHOICE_ARMS as KEYS

PARENT = "BTL1"
ACTIONS = (PARENT,"raw","CGR7","RPA7","RCF1","FMC1","NBD1")
CONFIG = {KEYS[0]:0.,KEYS[1]:1.}
FOLDS = 5
FEATURES = 256


def group_keys(g):
    if g!=0:
        raise ValueError("Unknown policy group")
    return KEYS


def describe(waves):
    # Preserve amplitude-invariant power, complex coherence and dispersion
    # relative to the shared reference, separately in time and frequency.
    u = waves/rms(waves)
    def domain(v):
        a = v.unflatten(-1,(16,-1))
        base = a[:,:1]
        innovation = a-base
        p = a.abs().square()
        power = p.mean(-1)
        change = innovation.abs().square().mean(-1)
        level = power[:,:1]+.001
        c = (innovation*base.conj()).mean(-1)/(level*(change+.000001)).sqrt()
        corr = (a[...,1:]*a[...,:-1].conj()).mean(-1)/(power+.001)
        spread = (p.square().mean(-1).sqrt()/(power+.001)).log1p()
        return torch.stack((power.log1p(),(20*change.sqrt()).log1p(),
              (change/(level+change)),c.real,c.imag,corr.real,corr.imag,spread),-1).flatten(2)
    return torch.cat((domain(u),domain(torch.fft.fft(u,norm="ortho"))),2)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.view = nn.Sequential(nn.Linear(FEATURES,96),nn.LayerNorm(96),nn.SiLU())
        self.context = nn.Sequential(nn.Linear(96*len(ACTIONS),160),nn.LayerNorm(160),
                 nn.SiLU(),nn.Dropout(.15),nn.Linear(160,96),nn.SiLU(),
                 nn.Linear(96,4*(len(ACTIONS)-1)))

    def forward(self,x):
        return self.context(self.view(x).flatten(1)).reshape(len(x),len(ACTIONS)-1,4)


def targets(scores,teacher):
    if scores.ndim!=3 or scores.shape[1]!=len(ACTIONS) or teacher.shape!=scores[:,0].shape:
        raise ValueError("Expected one source reference per example")
    confidence,label = teacher.softmax(1).max(1)
    hits = scores.argmax(2)==label[:,None]
    gain = ~hits[:,:1]&hits[:,1:]
    harm = hits[:,:1]&~hits[:,1:]
    event = gain.long()+2*harm.long()
    soft = (scores/2.).softmax(2).gather(2,label[:,None,None].expand(-1,len(ACTIONS),1)).squeeze(-1)
    return event,soft[:,1:]-soft[:,:1],confidence,hits


def loss(pred,event,delta,confidence):
    ce = F.cross_entropy(pred[:,:,:3].flatten(0,1),event.flatten(),reduction="none")
    aux = F.smooth_l1_loss(pred[:,:,3],delta,beta=.1,reduction="none")
    return ((ce.reshape_as(delta)+.5*aux)*confidence[:,None]).mean()


def utility(folds):
    p = folds[...,:3].softmax(-1)
    return p[...,1]-p[...,2]


def select(values,penalty):
    # values: fold x packet x action. Only positive estimated gains are used.
    score = values.mean(0)-penalty*values.std(0,unbiased=False)
    best,action = score.max(1)
    return torch.where(best>0,action+1,0)


def choose(waves,indices):
    return waves[torch.arange(len(waves),device=waves.device),indices]


class Recovery(nn.Module):
    def __init__(self,key,backbone,n):
        super().__init__()
        self.key,self.backbone,self.n = key,backbone,n
        self.penalty = CONFIG[key]
        self.cgr = cycle_field.Field(n)
        self.rpa = cycle_field.Field(n)
        self.rcf = receiver_filter.Filter()
        self.fmc = fold_mask.Recovery("FMC1",nn.Identity(),n)
        self.nbd = noise_bias.Recovery("NBD1",nn.Identity(),n)
        self.requires_grad_(False)
        self.policies = nn.ModuleList(Policy() for _ in range(FOLDS))

    @torch.no_grad()
    def options(self,y):
        if y.ndim!=2 or y.dtype!=torch.complex64 or y.size(1)!=self.n:
            raise ValueError("Expected native single-packet IQ")
        data = cycle_field.parts(self.backbone,y)
        z = data[-1]
        waves = (z,y,z+self.cgr(data),z+self.rpa(data),self.rcf(y,z),
                 self.fmc.estimate(fold_mask.describe(y,z)),self.nbd.estimates(data)["pre_noise"])
        return torch.stack(waves,1)

    def forward(self,y):
        waves = self.options(y)
        x = describe(waves)
        values = utility(torch.stack([p(x) for p in self.policies]))
        return choose(waves,select(values,self.penalty))


@torch.no_grad()
def grouped(models,y):
    model = next(iter(models.values()))
    waves = model.options(y)
    x = describe(waves)
    values = utility(torch.stack([p(x) for p in model.policies]))
    ids = {k:select(values,m.penalty) for k,m in models.items()}
    return {k:choose(waves,j) for k,j in ids.items()},ids

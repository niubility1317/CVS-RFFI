"""Conditional repair and damage probabilities on the frozen seven-waveform bank."""
import torch
from torch import nn
from torch.nn import functional as F
import packet_choice as base
from packet_choice import ACTIONS,PARENT,FOLDS,describe,choose
from panel import CONDITIONAL_CHOICE_ARMS as KEYS

CONFIG = {KEYS[0]:False,KEYS[1]:True}
ALTERNATIVES = len(ACTIONS)-1


def group_keys(g):
    if g!=0:
        raise ValueError("Unknown conditional group")
    return KEYS


class Conditional(base.Policy):
    def __init__(self):
        super().__init__()
        self.context[-1] = nn.Linear(96,1+2*ALTERNATIVES)
        self.register_buffer("error_rate",torch.tensor(.5))

    def forward(self,x):
        return self.context(self.view(x).flatten(1))

    def gains(self,x):
        return conditional_effects(self(x),self.error_rate)


def conditional_effects(logits,rate):
    # Undo the class-balancing weights to return to the natural source prior.
    bad,gain,harm = logits.split((1,ALTERNATIVES,ALTERNATIVES),-1)
    p = torch.sigmoid(bad+torch.logit(rate))
    return p*gain.sigmoid()-(1.-p)*harm.sigmoid()


def objective(logits,hits,rate):
    # Wrong and correct reference judgments have equal total training weight.
    bad,gain,harm = logits.split((1,ALTERNATIVES,ALTERNATIVES),-1)
    error = ~hits[:,:1]
    w = .5/torch.where(error,rate,1.-rate)
    status = F.binary_cross_entropy_with_logits(bad,error.float(),reduction="none")
    conditional = F.binary_cross_entropy_with_logits(torch.where(error,gain,harm),
                 torch.where(error,hits[:,1:],~hits[:,1:]).float(),reduction="none")
    return ((status+conditional.mean(1,True))*w).mean()


def threshold(oof,hits):
    # Out-of-fold gain distribution only. Use no more source interventions than
    # the number of base errors; ties at the cutoff keep the original.
    n = int((~hits[:,0]).sum())
    if not 0<n<len(hits) or len(oof)!=len(hits) or not oof.isfinite().all():
        raise ValueError("Invalid source error count or held utilities")
    return oof.amax(1).topk(n+1).values[-1].clamp_min(0.)


def select(utility,floor):
    best,i = utility.max(1)
    return torch.where(best>floor,i+1,0)


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        super().__init__(base.KEYS[0],backbone,n)
        self.key = key
        self.restrict = CONFIG[key]
        self.policies = nn.ModuleList(Conditional() for _ in range(FOLDS))
        self.register_buffer("cutoff",torch.tensor(0.))

    def gain(self,x):
        return torch.stack([p.gains(x) for p in self.policies]).mean(0)

    def forward(self,y):
        waves = self.options(y)
        value = self.gain(describe(waves))
        return choose(waves,select(value,self.cutoff if self.restrict else 0.))


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    waves = net.options(y)
    value = net.gain(describe(waves))
    ids = {k:select(value,m.cutoff if m.restrict else 0.) for k,m in models.items()}
    return {k:choose(waves,j) for k,j in ids.items()},ids

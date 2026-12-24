"""Estimate gains and two distinct damage risks from one packet's IQ proposals."""
import torch
from torch import nn
from torch.nn import functional as F

import packet_choice as base
from packet_choice import ACTIONS,PARENT,FOLDS,describe,choose
from conditional_choice import select,threshold
from panel import REPAIR_GUARD_ARMS as KEYS

# Extra unit cost for losing a repair, and a shared out-of-fold intervention floor.
CONFIG = dict(zip(KEYS,((False,False),(False,True),(True,False),(True,True)),strict=True))
EDITORS = len(ACTIONS)-2


def group_keys(group):
    if group!=0:
        raise ValueError("Only one shared action bank")
    return KEYS


def state(hits):
    # Index = 2 * BTL1 agrees + raw agrees with the frozen clean reference.
    return 2*hits[:,0].long()+hits[:,1].long()


def rates(hits):
    counts = torch.bincount(state(hits),minlength=4)
    if not counts.min()>0:
        raise ValueError("Missing a source transition")
    return counts.float()/len(hits)


def objective(logits,hits,prior):
    code = state(hits)
    status,branch = logits[:,:4],logits[:,4:].reshape(-1,4,EDITORS)
    local = branch[torch.arange(len(hits),device=code.device),code]
    likelihood = F.cross_entropy(status,code,reduction="none")
    conditional = F.binary_cross_entropy_with_logits(local,hits[:,2:].float(),reduction="none")
    return ((likelihood+conditional.mean(1))*(.25/prior[code])).mean()


def risks(logits,prior):
    # Undo state balancing before calculating the joint action probabilities.
    p = (logits[:,:4]+prior.log()).softmax(-1)
    cond = logits[:,4:].reshape(-1,4,EDITORS).sigmoid()
    # A raw pass-through has a deterministic outcome in each of the four states.
    raw = p.new_tensor([0.,1.,0.,1.]).expand(len(logits),4)
    prob = torch.cat((raw[:,:,None],cond),2)
    fix = (p[:,:2,None]*prob[:,:2]).sum(1)
    lost = p[:,2,None]*(1.-prob[:,2])
    common = p[:,3,None]*(1.-prob[:,3])
    return torch.stack((fix,lost,common),1)


def utility(terms,protect):
    fix,lost,common = terms.unbind(1)
    return fix-common-(2 if protect else 1)*lost


def decision(terms,key,cutoff):
    protect,limited = CONFIG[key]
    return select(utility(terms,protect),cutoff if limited else 0.)


class Transition(base.Policy):
    def __init__(self):
        super().__init__()
        self.context[-1] = nn.Linear(96,4+4*EDITORS)
        self.register_buffer("prior",torch.full((4,),.25))

    def forward(self,x):
        return self.context(self.view(x).flatten(1))

    def effects(self,x):
        return risks(self(x),self.prior)


class Recovery(base.Recovery):
    def __init__(self,key,backbone,n):
        if key not in CONFIG:
            raise ValueError("Unknown repair policy")
        super().__init__(base.KEYS[0],backbone,n)
        self.key = key
        self.policies = nn.ModuleList(Transition() for _ in range(FOLDS))
        self.register_buffer("cutoff",torch.tensor(0.))

    def measure(self,x):
        return torch.stack([p.effects(x) for p in self.policies]).mean(0)

    def forward(self,y):
        waves = self.options(y)
        values = self.measure(describe(waves))
        return choose(waves,decision(values,self.key,self.cutoff))


@torch.no_grad()
def grouped(models,y):
    net = next(iter(models.values()))
    waves = net.options(y)
    values = net.measure(describe(waves))
    actions = {k:decision(values,k,m.cutoff) for k,m in models.items()}
    return {k:choose(waves,i) for k,i in actions.items()},actions

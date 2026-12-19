"""Compare eight independent reward estimators with a fixed same-side IQ generator."""
import copy
import torch
from torch import nn
import margin_components as old
from panel import REWARD_FIELD_ARMS as ARMS

RULES=("base","discount","strict","agree","flip","consensus","drift","paired")
N=len(RULES)


def first(key):
    return ARMS[ARMS.index(key)//N*N]


def group(key):
    start=ARMS.index(first(key))
    return ARMS[start:start+N]


def generator(key):
    return old.ARMS[ARMS.index(key)//N*old.N]


def strip_controls(net):
    # Remove the two R142 controller blocks only after a strict parent load.
    # The generator's detached 352 features now pass directly to the new heads.
    net.editor.guard=nn.Identity()
    net.editor.value=nn.Identity()
    return net.eval().requires_grad_(False)


class Policy(nn.Module):
    def __init__(self):
        super().__init__()
        self.encode=nn.Sequential(nn.Linear(352,160),nn.SiLU(),nn.Linear(160,96))
        self.score=nn.Sequential(nn.Linear(96+128,128),nn.SiLU(),nn.Linear(128,9))

    def forward(self,features):
        common,local=features.split((352,128),1)
        return self.score(torch.cat((self.encode(common),local),1)).reshape(len(features),3,3)


def fractions(scores):
    # B x rule x three candidate logits x neutral/win/loss.
    b,n=scores.shape[:2]
    return old.coefficients(scores.flatten(0,1))[:,1:].reshape(b,n,2)


def propose(anchor,edits,scores):
    weights=fractions(scores)
    changes=weights[:,:,:1]*edits[:,0,None]+weights[:,:,1:]*edits[:,1,None]
    return anchor,changes,weights


def select(key,weights):
    slot=ARMS.index(key)%N
    return (weights[:,slot]>0).any(1).long()*(slot+1)


def choose(key,anchor,changes,weights):
    index=select(key,weights)
    selected=anchor+changes[:,ARMS.index(key)%N]
    return torch.where(index[:,None]>0,selected,anchor),index[:,None].float()


class Recovery(nn.Module):
    def __init__(self,key,n,parent=None):
        super().__init__()
        self.key=key
        self.parent=strip_controls(old.Recovery(generator(key),n) if parent is None else parent)
        prototype=Policy()
        self.editor=nn.ModuleList(copy.deepcopy(prototype) for _ in RULES)

    def scores(self,features):
        return torch.stack([p(features) for p in self.editor],1)

    @torch.no_grad()
    def proposals(self,y):
        anchor=self.parent.parent(y)
        edits,features,*_=self.parent.editor.components(y,anchor)
        return propose(anchor,edits,self.scores(features))

    @torch.no_grad()
    def forward(self,y):
        # Only the selected estimator is needed for a single deployed version.
        anchor=self.parent.parent(y)
        edits,features,*_=self.parent.editor.components(y,anchor)
        scores=self.editor[ARMS.index(self.key)%N](features)
        weights=old.coefficients(scores)[:,1:]
        return anchor+(weights[:,:1]*edits[:,0]+weights[:,1:]*edits[:,1])

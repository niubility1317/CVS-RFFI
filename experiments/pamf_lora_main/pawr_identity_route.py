"""Same-domain identity supervision for symmetric dual-path recovery decisions."""

import torch
from torch import nn
from torch.nn import functional as F

from . import pawr_branch_selection as route


MODES=('kl_rank','identity_rank','mix_rank','agreement')
EDGES=(0,4)
WEIGHTS=(0.,.25,.5,.75,1.)


def grid(paths):
    a=paths.real.new_tensor(WEIGHTS[1:-1])[None,:,None]
    middle=(1.-a)*paths[:,0:1]+a*paths[:,1:2]
    return torch.cat((paths[:,0:1],middle,paths[:,1:2]),dim=1)


def teacher_values(reference, candidates):
    """Soft preservation and top-class preservation against same-packet clean pseudo-labels."""
    ref=(reference/2.).log_softmax(-1)
    comparison=(candidates/2.).log_softmax(-1)
    soft=(ref.exp()[:,None]*(ref[:,None]-comparison)).sum(-1).clamp(0.,8.)
    pseudo=reference.argmax(-1)
    hit=candidates.argmax(-1)==pseudo[:,None]
    top=reference.topk(2).values
    gap=top[:,0]-top[:,1]
    reliability=.20+.80*gap/(gap+2.)
    # Preserve the clean decision first, with smooth utility between both
    # matching or both non-matching candidates.
    hard=(~hit).float()+.18*soft
    return soft,hard,reliability,hit


def rank_loss(gate, features, cost, confidence, keep):
    predicted=gate(features)
    preference=(-cost/.22).softmax(1)
    expected=-(preference*(-predicted).log_softmax(1)).sum(1)
    residual=F.smooth_l1_loss(predicted,cost,reduction='none').mean(1)
    # Put more weight on packets where candidate outputs have different
    # clean-class preservation, which is where selection changes outcomes.
    differs=(keep.any(1)&~keep.all(1)).float()
    weight=confidence*(1.+2.*differs)
    return ((expected+.35*residual)*weight).sum()/weight.sum().clamp_min(1.)


def minimum(cost, candidate):
    """Even exact ties resolve using the waveform rather than the candidate position."""
    idx=cost.argmin(1)
    best=cost.gather(1,idx[:,None]).squeeze(1)
    batch=torch.arange(len(cost),device=cost.device)
    for j in range(cost.shape[1]):
        tied=cost[:,j]==best
        waves=torch.stack((candidate[batch,idx],candidate[:,j]),1)
        use_j=route.waveform_order(waves).bool()
        idx=torch.where(tied&use_j,j,idx)
    return idx


def choices(kl, identity, mixture, feat, candidates):
    b=candidates[:,EDGES]
    u=minimum(kl(feat[:,EDGES]),b)
    v=minimum(identity(feat[:,EDGES]),b)
    w=minimum(mixture(feat),candidates)
    kl_choice=4*u
    id_choice=4*v
    return torch.stack((kl_choice,id_choice,w,torch.where(u==v,id_choice,w)),1)


class AdaptiveRecovery(nn.Module):
    """Both independently trained recovery paths run on every received packet."""

    def __init__(self, paths, rankers, mode):
        super().__init__()
        self.paths=paths
        self.kl,self.identity,self.mixture=rankers
        self.mode=MODES.index(mode)

    def forward(self,y):
        bases,mids=self.paths(y)
        z=grid(bases)
        f,_,_=route.evidence(y,z,grid(mids))
        c=choices(self.kl,self.identity,self.mixture,f,z)[:,self.mode]
        return route.selected_iq(z,c)

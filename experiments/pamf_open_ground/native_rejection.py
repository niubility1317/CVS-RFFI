"""Train the native representation against L-only counterexamples and their changed roles."""
import torch
from torch.nn import functional as F

from . import boundary
from .source import require

PLANS = {"pool18":["pool",0.018],"pool54":["pool",0.054],"pool162":["pool",0.162],"upper18":["upper",0.018],"upper54":["upper",0.054],"rank54":["rank",0.054],"joint54":["joint",0.054],"joint162":["joint",0.162]}
COLUMNS = ['native_nonmember', 'native_highest', 'native_cross', 'native_member',
           'native_hit', 'native_false', 'native_pressure', 'native_cost']


CHANNEL_COLUMNS = ['real_removed_cost','real_removed_R']


def objective(features, tau, plan, matched=False):
    require(features.shape==(882,160) and (plan in PLANS.values() or (matched and plan==['paired',.054])),
            'Native rejection task mismatch')
    mode,weight=plan
    h=F.normalize(features,dim=1)
    real=F.normalize(h[:30].reshape(6,5,160).mean(1),dim=-1)
    out=h[90:522]
    impostor=(out@real.T).amax(1)
    margin=80*(impostor-tau+.002)
    risks=F.softplus(margin)
    pool=risks.mean()
    worst=risks.topk(108,sorted=False).values.mean()
    actual,other=boundary.scores(features[:48])
    rank=F.softplus(80*(impostor[:,None]-actual.flatten()[None,:]+.01)).mean()
    # The exact same 72 queries may be enrolled in the rotating virtual gallery.
    probe=out[:72].reshape(12,6,160)
    center=F.normalize(h[522:].reshape(12,6,5,160).mean(2),dim=-1)
    score=probe@center.transpose(1,2)
    own=score.diagonal(dim1=1,dim2=2)
    wrong=score.masked_fill(torch.eye(6,dtype=torch.bool,device=h.device),-torch.inf).amax(-1)
    genuine=F.softplus(80*(tau+.002-actual))
    fresh=F.softplus(80*(tau+.002-own))
    keep=.5*((genuine*(actual>other)).mean()+(fresh*(own>wrong)).mean())
    if matched:
        # Hold the other five measured slots fixed. Exclude this genuine probe's own
        # radio and insert the matching virtual slot in each of 12 independent rosters.
        q=h[30:48].reshape(6,3,160)
        alternate=torch.einsum('isd,gid->gis',q,center)
        absent=torch.maximum(other.unsqueeze(0),alternate)
        removed=F.softplus(80*(absent-tau+.002)).mean()
    if mode=='paired':
        loss=weight*(.25*pool+.25*removed+.5*keep)
    else:
        loss=weight*dict(pool=pool,upper=worst,rank=rank,joint=.5*(pool+keep))[mode]
    stats=torch.stack([pool,worst,rank,keep,((actual>=tau)&(actual>other)).float().mean(),
                       (impostor>=tau).float().mean(),torch.sigmoid(margin).mean(),loss])
    if matched:
        stats=torch.cat((stats,torch.stack([removed,(absent<tau).float().mean()])))
    return loss,stats.detach()

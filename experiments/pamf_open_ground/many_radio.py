"""Native, bidirectional episode matching. No learned head and no decision threshold."""
import torch
from torch.nn import functional as F

from .source import require

PLANS = {f'{family}{group}{transform}_e75': [group=='MixMany', transform=='Delta']
         for group in ('Many','MixMany') for family in ('tone','field')
         for transform in ('Raw','Delta')}
SCREENS = {key: ['field' if key.startswith('field') else 'tone', 'Flip', 1/16, 16]
           for key in PLANS}
COEFFICIENTS = [.162/16, 80., .01]
COLUMNS = ['many_query','many_support','many_top1','many_reverse_top1','many_own',
           'many_rival','many_margin','many_background','many_scale','many_measured','many_cost']


def similarity(q, p, delta):
    """For Delta compare directions around each side's own 72 matched virtual devices."""
    _, slope, _ = COEFFICIENTS
    scale = q.new_tensor(slope)
    if delta:
        q = q - q[:72].detach().mean(0)
        p = p - p[:72].detach().mean(0)
        # Keep roughly the uncentered logit spread. Common shifts and their scale
        # are nuisance statistics, not shortcut gradients through this objective.
        vq, vp = (x[:72].detach().square().sum(1).mean() for x in (q,p))
        scale = scale * (vq*vp).clamp_min(1.e-12).sqrt()
        q, p = F.normalize(q,dim=1), F.normalize(p,dim=1)
    return q @ p.T, scale


def objective(native, plan):
    """432 distinct virtual probes. First 72 have 5-packet references, 360 are negative only."""
    require(native.shape==(882,160) and plan in PLANS.values(), 'Expected full L matching episode')
    mixed, delta = plan
    weight, slope, margin = COEFFICIENTS
    z = F.normalize(native,dim=1)
    q = z[90:522]
    p = F.normalize(z[522:].view(72,5,160).mean(1),dim=1)
    if mixed:
        p = torch.cat((p, F.normalize(z[:30].view(6,5,160).mean(1),dim=1)))
        q = torch.cat((q, z[30:48]))
    sim, scale = similarity(q,p,delta)
    # Use each class's true positives together. Other measured samples of the
    # same device are never assigned to a different class or counted as outsiders.
    match = torch.zeros_like(sim,dtype=torch.bool)
    match[:72,:72].fill_diagonal_(True)
    if mixed:
        measured = torch.arange(6,device=z.device).repeat_interleave(3)+72
        match[torch.arange(432,450,device=z.device),measured] = True
    scores = scale*sim - (slope*margin)*match
    per_probe = -(scores.log_softmax(1)*match).sum(1)
    per_support = -(scores.log_softmax(0)*match).sum(0)/match.sum(0)
    forward = per_probe[:72].mean()
    reverse = per_support[:72].mean()
    radio = .5*(forward+reverse)
    real = .5*(per_probe[432:].mean()+per_support[72:].mean()) if mixed else radio.new_zeros(())
    total = weight*(.5*(real+radio) if mixed else radio)
    with torch.no_grad():
        own = sim[:72,:72].diagonal()
        other = sim.masked_fill(match,-torch.inf)
        rival = other[:72].amax(1)
        back = other[:,:72].amax(0)
        detail = torch.stack([forward,reverse,(own>rival).float().mean(),(own>back).float().mean(),
                              own.mean(),rival.mean(),(own-rival).mean(),sim[72:432].amax(1).mean(),
                              scale,real,total])
    return total, detail.detach()

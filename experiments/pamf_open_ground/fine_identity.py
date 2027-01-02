"""Train individual radio matching away from the original six classifier directions."""
import torch
from torch.nn import functional as F

from .source import require

PLANS = {f'{wave}{space}{strength}_e75': [space=='Ortho',strength/1000]
         for space in ('Center','Ortho') for wave in ('tone','field') for strength in (10,40)}
SCREENS = {k: ['field' if k.startswith('field') else 'tone','Flip',1/16,16] for k in PLANS}
SLOPE = 12.
COLUMNS = ['fine_forward','fine_reverse','fine_top1','fine_back1','fine_positive',
           'fine_negative','fine_gap','fine_background','fine_energy','fine_cost']


def objective(native,weight,plan):
    """Only the 72 paired virtual radios have references. All 432 probes compete."""
    require(native.shape==(882,160) and weight.shape==(6,160) and plan in PLANS.values(),
            'Expected the original reader and complete virtual enrollment episode')
    remove,alpha=plan
    x=native[90:].float()
    q,p=x[:432],x[432:]
    q=q-q.mean(0)
    p=p-p.mean(0)
    full=q.detach().square().sum()
    if remove:
        basis=torch.linalg.qr(weight.detach().float().T,mode='reduced').Q
        q=q-(q@basis)@basis.T
        p=p-(p@basis)@basis.T
    # Center and optionally project before any normalization. The projected
    # objective sends no direct gradient through the six class directions.
    energy=q.detach().square().sum()/full.clamp_min(1.e-12)
    gallery=F.normalize(F.normalize(p,dim=1).view(72,5,160).mean(1),dim=1)
    sim=F.normalize(q,dim=1)@gallery.T
    labels=torch.arange(72,device=x.device)
    forward=F.cross_entropy(SLOPE*sim[:72],labels)
    reverse=F.cross_entropy(SLOPE*sim.T,labels)
    cost=alpha*.5*(forward+reverse)
    with torch.no_grad():
        own=sim[:72].diagonal()
        other=sim.clone()
        other[labels,labels]=-torch.inf
        rival=other[:72].amax(1)
        back=other.amax(0)
        stats=torch.stack([forward,reverse,(own>rival).float().mean(),(own>back).float().mean(),
                           own.mean(),rival.mean(),(own-rival).mean(),sim[72:].amax(1).mean(),energy,cost])
    return cost,stats.detach()

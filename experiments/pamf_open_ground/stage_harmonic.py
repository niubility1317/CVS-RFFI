"""Train five enrollment prefixes using source radios and the same unseen probes throughout."""
import numpy as np
import torch
from torch.nn import functional as F

from .harmonic_open import harmonic
from .source import require

PLANS={f'{style}{goal}20{scale}_e75':[goal=='Stay',scale=='Full']
       for goal in ('Path','Stay') for style in ('tone','field') for scale in ('Lite','Full')}
SCREENS={k:['field' if k.startswith('field') else 'tone','Flip',1. if v[1] else 1/16,16] for k,v in PLANS.items()}
STAGES=(6,8,11,16,26)
COEFFICIENTS=[.04,4.,.5]
COLUMNS=[f'path_{key}{n}' for n in STAGES for key in ('A','R','H')]+[
    'path_pre','path_post','path_joint','path_core','path_stay','path_cost']


def offsets(index):
    """Keep the 20 specific virtual packets paired through all five registrations."""
    return (np.arange(20)+(index%12)*6)%72


def stage_loss(scores,tau,stay):
    require(scores.shape==(450,26) and -1<tau<1,'Need 18 real, 432 virtual probes and 26 possible entries')
    weight,sharp,share=COEFFICIENTS
    beta=sharp/max(1.-tau,.001)
    truth=torch.cat((torch.arange(6,device=scores.device).repeat_interleave(3),
                     torch.arange(6,26,device=scores.device)))
    stats=[]
    before=[]
    slots=[]
    for stage,n in enumerate(STAGES):
        active=n-6
        current=scores[:,:n]
        g=current[:18+active]
        who=truth[:18+active,None]
        own=g.gather(1,who).squeeze(1)
        rival=g.scatter(1,who,-torch.inf).amax(-1)
        accepted=torch.sigmoid(beta*(own-rival.clamp_min(tau)))
        # Per-device weighting. Six real radios have three packets each.
        a=(accepted[:18].sum()/3+accepted[18:].sum())/n
        reject=torch.sigmoid(beta*(tau-current[18+active:].amax(-1)))
        # Every background packet is used. Together they carry ten device weights.
        future=20-active
        r=(reject[:future].sum()+10*reject[future:].mean())/(future+10)
        stats.extend((a,r,harmonic(a,r)))
        slots.append(stats[-1])
        if stage<len(STAGES)-1:
            before.append(reject[:STAGES[stage+1]-n])
    pre=torch.cat(before)
    last=accepted[18:]
    joint=(pre*last).mean()
    log_h=-torch.stack(slots).clamp_min(1.e-12).log().mean()
    log_joint=-.5*joint.clamp_min(1.e-12).log()
    loss=weight*((1-share)*log_h+share*log_joint if stay else log_h)
    return loss,torch.stack([*stats,pre.mean(),last.mean(),joint,log_h,log_joint,loss]).detach()


def step(bank,reader,native,index,tau,stay):
    require(not reader.training and native.shape==(882,160), 'Expected the screened ground episode')
    ref=int(bank.ref[index])
    start=(index%12)*6
    ids=bank.ids[index,:72].roll(-start,0)[:20]
    with torch.no_grad():
        # Rebuild support from the current model. No later probe or gradient enters the roster.
        supports=torch.cat((bank.real[ref],bank.radio[ref,ids])).flatten(0,1)
        require(supports.shape==(520,2,256),'Missing real or virtual support packets')
        z=torch.cat([reader.features(x)for x in supports.split(130)])
        p=F.normalize(F.normalize(z,dim=-1).reshape(26,20,160).mean(1),dim=1)
    q=torch.cat((native[30:48],native[90:162].roll(-start,0),native[162:522]))
    return stage_loss(F.normalize(q,dim=1)@p.T,tau,stay)

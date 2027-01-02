"""Protect correct nominations across phase without changing the deployed classifier."""
import math

import torch
from torch.nn import functional as F

from .source import require

PLANS = {f'{wave}{angles}{goal}_e75': [angles=='Orbit',goal=='Swap']
         for angles in ('Zero','Orbit') for wave in ('tone','field') for goal in ('Keep','Swap')}
SCREENS = {k: ['field' if k.startswith('field') else 'tone','Flip',1.,16] for k in PLANS}
COEFFICIENTS = [.02,4.,.5]
COLUMNS = ['keep_phases','keep_real_B','keep_real_lost','keep_real_accept','keep_real_reject',
           'keep_virtual_B','keep_virtual_lost','keep_virtual_accept','keep_virtual_reject',
           'keep_risk','keep_absent','keep_cost']


def rotations(x):
    """Return the seven remaining unit rotations. The original readout supplies angle zero."""
    require(x.shape==(24,2,256),'Expected one supervised K20 probe group')
    a=torch.arange(1,8,device=x.device,dtype=x.dtype)*(math.pi/4)
    cs,sn=a.cos()[:,None,None],a.sin()[:,None,None]
    i,q=x.unbind(1)
    return torch.stack((cs*i-sn*q,sn*i+cs*q),dim=2).reshape(168,2,256)


def objective(features,support,tau,plan):
    """Known and virtual groups have equal total weight even though they have different sizes."""
    require(plan in PLANS.values() and -1<tau<1 and support.shape==(240,160)
            and features.shape==(8 if plan[0] else 1,24,160),'Invalid protected episode')
    weight,sharp,extra=COEFFICIENTS
    scale=sharp/max(1-tau,.001)
    gallery=F.normalize(F.normalize(support,dim=1).reshape(2,6,20,160).mean(2),dim=-1)
    q=F.normalize(features,dim=-1)
    risks=[]
    swaps=[]
    metrics=[]
    for kth,group in enumerate((q[:,:18],q[:,18:])):
        idx=torch.arange(6,device=q.device).repeat_interleave(3 if kth==0 else 1)
        scores=group@gallery[kth].T
        mask=F.one_hot(idx,6).bool()
        own=(group*gallery[kth,idx]).sum(-1)
        rival=scores.masked_fill(mask,-torch.inf).amax(-1)
        first=own>rival
        # Class index j is now assigned to the other, physically distinct radio.
        # The five competitors are unchanged, and only the probe gets repelled.
        alt=(group*gallery[1-kth,idx].detach()).sum(-1)
        off=(group@gallery[kth].detach().T).masked_fill(mask,-torch.inf).amax(-1)
        absent=torch.maximum(off,alt)
        risks.append((F.softplus(scale*(tau-own))*first).mean())
        swaps.append(F.softplus(scale*(absent-tau)).mean())
        metrics.extend([first.float().mean(),(first&(own<tau)).float().mean(),
                        (first&(own>=tau)).float().mean(),(absent<tau).float().mean()])
    positive=torch.stack(risks).mean()
    negative=torch.stack(swaps).mean()
    loss=weight*(positive+extra*negative if plan[1] else positive)
    return loss,torch.stack([q.new_tensor(len(q)),*metrics,positive,negative,loss]).detach()


def step(bank,reader,iq,native,index,tau,plan):
    from .twenty_ground import objective as original
    require(not reader.training and iq.shape==(882,2,256) and native.shape==(882,160),
            'The registered probes must be taken from the original ground step')
    ref,start=int(bank.ref[index]),(index%12)*6
    ids=bank.ids[index,start:start+6]
    support=reader.features(torch.cat((bank.real[ref],bank.radio[ref,ids])).flatten(0,1))
    baseline,detail=original(native,support,start,tau)
    def take(z):
        return torch.cat((z[30:48],z[90+start:96+start]))
    z=take(native).unsqueeze(0)
    if plan[0]:
        more=reader.features(rotations(take(iq))).view(7,24,160)
        z=torch.cat((z,more))
    extra,stats=objective(z,support,tau,plan)
    return baseline+extra,torch.cat((detail,stats))

"""Relative rejection against matched clean/noisy references with changing registrations."""
import numpy as np
import torch
from torch.nn import functional as F

from .source import require
from . import virtual

PLANS={"pair6":[0.006,0,0],"pair18":[0.018,0,0],"pair54":[0.054,0,0],"both6":[0.006,0,0.006],"swap6":[0.006,0.006,0],"swap18":[0.018,0.018,0],"swap54":[0.054,0.054,0],"anchor18":[0.018,0.018,0.006]}
RECOVERY={'save6': [0.018, 0, 0, 0.006], 'save18': [0.018, 0, 0, 0.018], 'save54': [0.018, 0, 0, 0.054], 'turn6': [0.018, 0.018, 0, 0.006], 'turn18': [0.018, 0.018, 0, 0.018], 'turn54': [0.018, 0.018, 0, 0.054], 'deep18': [0.054, 0, 0, 0.018], 'deep54': [0.054, 0, 0, 0.054]}
TRAJECTORIES={'track18': [0.018, 0, 0.018, 2, 1], 'track54': [0.018, 0, 0.054, 2, 1], 'hard54': [0.054, 0, 0.054, 2, 1], 'turnT': [0.018, 0.018, 0.054, 2, 1], 'clean60': [0.018, 0, 0.054, 3, 0], 'clean80': [0.018, 0, 0.054, 4, 0], 'track60': [0.018, 0, 0.054, 3, 1], 'track80': [0.018, 0, 0.054, 4, 1]}
SUPPORT_SEED=2026123053
COLUMNS=['paired_rank','swap_rank','paired_calibration','fraction_ordered',
         'virtual_first','virtual_accept','relative_loss']


class Registration:
    def __init__(self,bank,clean,mask):
        self.bank=bank
        self.mask=mask
        x=virtual.normalize(torch.complex(clean[...,0,:],clean[...,1,:])).reshape(6,15,6,10,256)
        cell=x.mean(3)
        self.center=cell.mean(2,keepdim=True)
        self.family=.75*(cell-self.center)
        self.residual=(x-cell[:,:,:,None]).flatten(2,3)
        rng=np.random.default_rng(SUPPORT_SEED)
        donors=np.stack([rng.permutation(60)[:30] for _ in bank.plan])
        self.draw=torch.utils.dlpack.from_dlpack(donors).to(clean.device)
        require(len(bank.plan)==5550 and bank.count==432,'Expected 432 fresh queries per step')
        bank.info.update(registered_virtual_support=5550*30,registered_virtual_queries=5550*6,
                         registered_profiles=int(torch.unique(bank.ids[:,:6]).numel()))

    def batch(self,i):
        scene,d,_,*_=self.bank.plan[i]
        ids=self.bank.ids[i,:6]
        source=self if self.mask[i] else self.bank
        centers=source.center[scene,d]+source.family[scene,d,ids%6]+self.bank.delta[d,ids]
        noise=source.residual[scene,d,self.draw[i]].reshape(6,5,256)
        x=virtual.normalize(centers[:,None,:]+noise)
        return torch.stack((x.real,x.imag),dim=-2).reshape(30,2,256)


def rank(g,neg):
    # Centered paired score difference, not an absolute push on both distributions.
    return F.softplus(40.*(neg[:,None]-g[None,:]+.01)).mean()


def objective(z,tau,weights):
    w,swap,protect=weights
    require(z.shape==(552 if swap else 522,160),'Wrong relative exposure geometry')
    h=F.normalize(z,dim=1)
    center=F.normalize(h[:30].reshape(6,5,160).mean(1),dim=1)
    real=h[30:48]
    outsider=h[90:522]
    real_scores=real@center.T
    g=real_scores.gather(1,torch.arange(6,device=z.device).repeat_interleave(3)[:,None]).flatten()
    u=(outsider@center.T).amax(1)
    order=rank(g,u)
    fraction=(g[:,None]>u[None,:]).float().mean()
    calibrated=.5*(F.softplus(40*(tau-g)).mean()+F.softplus(40*(u-tau)).mean())
    reverse=hit=accepted=h.new_zeros(())
    if swap:
        second=F.normalize(h[522:].reshape(6,5,160).mean(1),dim=1)
        score=outsider[:6]@second.T
        gg=score.diagonal()
        hit=(gg==score.amax(1)).float()
        accepted=(hit*(gg>=tau)).mean()
        hit=hit.mean()
        # The same six profiles are now registered. The 426 others stay outside.
        reverse=.5*(rank(gg,(real@second.T).amax(1))+rank(gg,(outsider[6:]@second.T).amax(1)))
    total=w*order+swap*reverse+protect*calibrated
    return total,torch.stack((order,reverse,calibrated,fraction,hit,accepted,total)).detach()

"""Ground-only paired inclusion/removal of measured and virtual identities."""
import numpy as np
import torch
from torch.nn import functional as F

from . import virtual
from .source import require, simulate
from .worker import SCENES, array

PLANS = {f'{family}{mode}{rule}_e75': [mode == 'Scene', rule == 'Both']
         for mode in ('Pool','Scene') for family in ('tone','field') for rule in ('Rank','Both')}
SCREENS = {key: ['field' if key.startswith('field') else 'tone', 'Flip', 1/16, 16] for key in PLANS}
COEFFICIENTS = [.162/16, 80., .005]
COLUMNS = ['switch_real_A','switch_real_R','switch_real_joint',
           'switch_radio_A','switch_radio_R','switch_radio_joint',
           'switch_background_R','switch_real_cost','switch_radio_cost',
           'switch_background_cost','switch_cost']


def support_bank(clean, source, draws, channel_seed):
    """Five different L residuals for each enrolled identity. Independent packet channels."""
    x, order, rx, day, ids = source
    require(len(x)==len(ids)==6300 and order.shape==(15,6,70)
            and clean.shape==(15,1728,5,2,256) and draws.shape==(15,1728,11),
            'Expected the F0 L-only gallery and support/query donors')
    require((np.diff(np.sort(draws, axis=-1), axis=-1)>0).all(), 'Support/query donors overlap')
    take = np.take_along_axis(order.reshape(15,420), draws[:,:,:5].reshape(15,-1), axis=1).ravel()
    # The support key is distinct from the query key in membership.Bank.
    keys = [f'{ids[k]}:virtual-support:{(i//5)%1728}:{i%5}' for i,k in enumerate(take)]
    clean_iq = array(clean).reshape(-1,2,256)
    bank = clean.new_empty((6,*clean.shape))
    for index, scene in enumerate(SCENES[1:]):
        # Bound CPU memory by one receiver and day at a time.
        for a in range(15):
            r = range(a*1728*5,(a+1)*1728*5)
            y = simulate(clean_iq,r,rx[take],day[take],keys,scene,training_seed=channel_seed)
            h = torch.utils.dlpack.from_dlpack(np.ascontiguousarray(y)).to(clean.device)
            z = virtual.normalize(torch.complex(h[:,0],h[:,1]))
            bank[index,a].copy_(torch.stack((z.real,z.imag),dim=1).reshape(1728,5,2,256))
        require(bool(torch.isfinite(bank[index]).all()), 'Invalid support')
        print('SOURCE_SWITCH_GALLERY',scene,15*1728*5,flush=True)
    return bank


def paired(probe, gallery, labels, tau, both):
    """A single query must be accepted correctly, then rejected with its own row absent."""
    _, slope, half = COEFFICIENTS
    index = labels.view(1,-1,1).expand(len(gallery),-1,-1)
    matrix = probe @ gallery.transpose(1,2)
    own = matrix.gather(-1, index).squeeze(-1)
    # One absent slot per query, not one fixed slot per episode.
    negative = probe @ gallery.detach().transpose(1,2)
    other = negative.scatter(2,index,-torch.inf).amax(-1)
    lower, upper = tau + half - own, other - tau + half
    violation = 2*torch.maximum(lower,upper) if both else lower+upper
    loss = F.softplus(slope*violation).mean()
    a = (own>=tau)&(own>other)
    r = other<tau
    values = torch.stack([v.float().mean() for v in (a,r,a&r)])
    return loss, values


def objective(native, tau, plan):
    require(native.shape==(882,160) and plan in PLANS.values() and tau is not None,
            'Wrong native two-role gallery')
    weight, slope, half = COEFFICIENTS
    z = F.normalize(native,dim=-1)
    known = F.normalize(z[:30].reshape(6,5,160).mean(1),dim=-1)
    radio = F.normalize(z[522:].reshape(12,6,5,160).mean(2),dim=-1)
    gallery = torch.cat((known.expand(12,-1,-1),radio),dim=1)
    idx = torch.arange(6,device=z.device)
    real, rstat = paired(z[30:48].expand(12,-1,-1),gallery,idx.repeat_interleave(3),tau,plan[1])
    virt, vstat = paired(z[90:162].reshape(12,6,160),gallery,idx+6,tau,plan[1])
    # 360 distinct non-gallery probes, 30 per group. They never serve as positives in this step.
    outside = (z[162:522].reshape(12,30,160) @ gallery.detach().transpose(1,2)).amax(-1)
    background = F.softplus(slope*(outside-tau+half)).mean()
    total = weight*(real+virt+background)/3
    extra = torch.stack([(outside<tau).float().mean(),real,virt,background,total])
    return total, torch.cat((rstat,vstat,extra)).detach()

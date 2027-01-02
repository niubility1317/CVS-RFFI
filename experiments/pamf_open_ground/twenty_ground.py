"""Ground-domain 20-packet enrollment. No received target packets or downstream models."""
import numpy as np
import torch
from torch.nn import functional as F

from . import virtual, support_channels
from .harmonic_open import harmonic
from .source import require
from .worker import array

SEED=2027010220
PLANS={f'{style}{receiver}20{weight}_e75':[receiver=='Day',weight=='Full']
       for receiver in ('Cross','Day') for style in ('tone','field') for weight in ('Lite','Full')}
SCREENS={k:['field' if k.startswith('field') else 'tone','Flip',1. if v[1] else 1/16,16] for k,v in PLANS.items()}
COEFFICIENTS=[.04,4.,.2]
COLUMNS=['k20_real_A','k20_real_R','k20_real_H','k20_mixed_A','k20_mixed_R','k20_mixed_H',
         'k20_virtual_A','k20_virtual_R','k20_virtual_H','k20_absent','k20_background','k20_cost']


def conditions(shape,seed):
    """Each 20-support identity contains three or four packets per simulated condition."""
    require(shape[-1]==20,'Twenty supports required')
    rng=np.random.default_rng(seed)
    full=[rng.random((*shape[:-1],6)).argsort(-1) for _ in range(4)]
    return np.concatenate(full,axis=-1)[...,:20].copy()


def cells(plan,same):
    ref=np.asarray([a for _,a,b,*_ in plan])
    probe=np.asarray([b for _,a,b,*_ in plan])
    require(((ref//3!=probe//3)&(ref%3!=probe%3)).all(), 'Original endpoints must differ')
    return 3*(probe//3)+ref%3 if same else ref


def support_donors(draws):
    from .repeat_views import donors
    # donors() already excludes all 11 original and four independent preview positions.
    extra=donors(draws).reshape(*draws.shape[:2],33)
    return np.concatenate((draws[:,:,:5],extra[:,:,:15]),axis=-1)


def iq(z):
    z=virtual.normalize(z)
    return torch.stack((z.real,z.imag),dim=-2)


class Enrollment:
    @torch.no_grad()
    def __init__(self,bank,source,full,residual,draws,plan,staged=False,custom=None):
        x,order,rx,day,ids=source
        require(len(x)==len(ids)==6300 and order.shape==(15,6,70)
                and plan in PLANS.values() and full.shape==(15,1728,256)
                and bank.ids.shape==(5550,432) and residual.shape==(15,420,256),
                'Only the screened labeled ground bank')
        def put(v):
            return torch.utils.dlpack.from_dlpack(np.ascontiguousarray(v)).to(full.device)
        self.ref=cells(bank.plan,plan[0])
        self.ids=bank.ids
        positions=np.random.default_rng(SEED).random(order.shape).argsort(-1)[:,:,:20]
        k=np.take_along_axis(order,positions,axis=-1).ravel()
        scenes=conditions(positions.shape,SEED+1)
        keys=[f'{ids[j]}:real20' for j in k]
        self.real=put(support_channels.process(x[k],rx[k],day[k],keys,scenes,SEED))
        donor=support_donors(draws)
        scenes=conditions(donor.shape,SEED+2)
        self.radio=full.real.new_empty((15,1728,20,2,256))
        for a in range(15):
            # Keep original slot keys solely to match channel realizations between arms.
            delta=residual[a,put(donor[a])] if custom is None else torch.cat((custom[a,:,:5],custom[a,:,11:]),1)
            clean=array(iq(full[a,:,None]+delta))
            k=order[a].reshape(-1)[donor[a].ravel()]
            keys=[f'{ids[j]}:radio20:{i//20}:{i%20}' for i,j in enumerate(k)]
            y=put(support_channels.process(clean,rx[k],day[k],keys,scenes[a],SEED))
            self.radio[a].copy_(iq(torch.complex(y[...,0,:],y[...,1,:])))
            print('SOURCE_K20_POOL',a,len(k),flush=True)
        require(self.real.shape==(15,6,20,2,256) and bool(self.radio.isfinite().all()),
                'Missing K20 references')
        if staged:
            from .stage_harmonic import offsets
            columns=np.stack([offsets(i)for i in range(5550)])
            selected=np.take_along_axis(array(bank.ids)[:,:72],columns,axis=1)
        else:
            selected=array(bank.ids)[:,:72].reshape(5550,12,6)[np.arange(5550),np.arange(5550)%12]
        freq=np.bincount(selected.ravel(),minlength=1728)
        require(freq.min()>0,'Unobserved virtual radio in K20 enrollment')
        bank.info.update(k20_plan=plan,k20_seed=SEED,k20_real_pool=1800,k20_radio_pool=518400,
                         k20_real_visits=666000,k20_radio_visits=20*selected.size,
                         k20_min=int(freq.min()),k20_max=int(freq.max()),k20_queries=selected.size)

    def step(self,reader,native,index,tau):
        ref,start=int(self.ref[index]),(index%12)*6
        radio=self.radio[ref,self.ids[index,start:start+6]]
        support=reader.features(torch.cat((self.real[ref],radio)).flatten(0,1))
        return objective(native,support,start,tau)


def objective(native,support,start,tau):
    require(native.shape==(882,160) and support.shape==(240,160) and start in range(0,72,6)
            and -1<tau<1,'K20 episode mismatch')
    weight,sharp,share=COEFFICIENTS
    slope=sharp/max(1-tau,.001)
    proto=F.normalize(F.normalize(support,dim=-1).reshape(2,6,20,160).mean(2),dim=-1)
    measured=F.normalize(native[30:48].view(6,3,160),dim=-1)
    radio=F.normalize(native[90:522],dim=-1).roll(-start,0)
    # Exactly six matched pairs, with 426 other distinct virtual transmitters.
    vq=radio[:6,None].expand(-1,3,-1)
    all_real=torch.ones(6,device=native.device,dtype=torch.bool)
    alt=torch.arange(6,device=native.device)%2==0
    use=torch.stack((all_real,alt,~alt,~all_real))
    gallery=torch.where(use[...,None],proto[0],proto[1])
    enrolled=torch.where(use[...,None,None],measured,vq)
    absent=torch.where(use[...,None,None],vq,measured)
    score=(enrolled.flatten(1,2)@gallery.detach().transpose(1,2)).view(4,6,3,6)
    own=(enrolled*gallery[:,:,None]).sum(-1)
    rival=score.masked_fill(torch.eye(6,device=native.device,dtype=torch.bool)[:,None,:],-torch.inf).amax(-1)
    other=(absent.flatten(1,2)@gallery.detach().transpose(1,2)).amax(-1)
    bg=(radio[6:]@gallery.detach().transpose(1,2)).amax(-1)
    a=torch.sigmoid(slope*(own-rival.clamp_min(tau))).mean((1,2))
    left=torch.sigmoid(slope*(tau-other)).mean(1)
    rest=torch.sigmoid(slope*(tau-bg)).mean(1)
    r=share*left+(1-share)*rest
    h=harmonic(a,r)
    value=-weight*h.clamp_min(1.e-12).log().mean()
    v=torch.stack((a,r,h),1)
    return value,torch.cat((v[0],v[1:3].mean(0),v[3],torch.stack((left.mean(),rest.mean(),value)))).detach()

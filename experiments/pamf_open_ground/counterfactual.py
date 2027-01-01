"""Counterfactual 6-member galleries and source-only pOwn54 soft labels."""
import numpy as np
import torch
from torch.nn import functional as F

from . import boundary
from .source import require
from .worker import array

DRAW = 2027010228
TEACHER = '20261231-phase1-pamf-same-scene-guard-wisig-m8-r61/pOwn54_e75'
TEACHER_CODE = '2e1c55a803725eeabdee7e85dd2762cfdbe9c14a'
VARIANTS = {'spread':[0,0], 'field':[.5,.5]}
ROLES = {'Base':[0,0], 'Swap':[.018,0], 'Keep':[0,.25], 'Both':[.018,.25]}
PLANS = {v+k+'_e75':[p,*w] for v,p in VARIANTS.items() for k,w in ROLES.items()}
COLUMNS = ['role_tau','role_genuine','role_absent','role_background','role_real_both',
           'role_virtual_both','role_cost','soft_correct','soft_kl','soft_agree','soft_cost']


def generate(cells, ids, plan):
    from . import field_profiles
    require(cells.shape==(15,6,256) and ids.shape==(5550,432)
            and plan in PLANS.values(), 'Expect every pOwn54 labeled cell')
    parts=field_profiles.components(array(cells).astype(np.complex128), DRAW, 1728)
    value=field_profiles.variant(parts,plan[0])
    delta=torch.utils.dlpack.from_dlpack(np.ascontiguousarray(value,dtype=np.complex64)).to(cells.device)
    require(bool(torch.isfinite(delta).all()), 'Invalid source offsets')
    row=cells.mean(1,keepdim=True)+delta
    return row,dict(counterfactual_draw=DRAW,projection_field=plan[0],
                    delta_rms=float(delta.abs().square().mean().sqrt()))


def load_teacher(reader, root, source, contract, seed):
    from .new_population import inspect, load_tail
    from .source import read
    folder=root/'runs'/TEACHER
    inspect(folder,source,seed,contract)
    c=read(folder/'source/complete.json')['config']
    require(c['code_commit']==TEACHER_CODE and c['open_extension']=='pOwn54_e75' and
            c['scene_guard']==[.054,0] and c['member']==[1,.162,0,0] and
            c['parent_source']==str(source), 'Unmatched source teacher')
    load_tail(reader,folder,source)
    return reader


@torch.no_grad()
def table(teacher, bank):
    require(not teacher.training and not any(p.requires_grad for p in teacher.parameters())
            and bank.shape==(6,15,6,2,5,2,256), 'Frozen teacher on L only')
    logits=torch.cat([teacher.classify_features(teacher.features(x))
                      for x in bank.reshape(-1,2,256).split(128)])
    require(logits.shape==(5400,6) and bool(torch.isfinite(logits).all()), 'Invalid teacher logits')
    return logits.reshape(6,15,6,2,5,6)


def preserve(logits, teacher):
    require(logits.shape==teacher.shape==(48,6) and not teacher.requires_grad, 'Unexpected measured set')
    idx=torch.arange(6,device=logits.device)
    labels=torch.cat([idx.repeat_interleave(5),idx.repeat_interleave(3)])
    ok=teacher.argmax(1)==labels
    div=4*F.kl_div(F.log_softmax(logits.float()/2,dim=1),
                   F.softmax(teacher.float()/2,dim=1),reduction='none').sum(1)
    cost=(div*ok).mean()
    hit=(teacher.argmax(1)==logits.argmax(1)).float().mean()
    return cost,torch.stack((ok.float().mean(),cost,hit)).detach()


def roles(z, clean_support, tau, index):
    """Each of 12 groups has two complementary six-class galleries for the exact same queries."""
    require(z.shape==(882,160) and clean_support.shape==(30,160) and tau is not None,
            'Wrong registered or nonmember batch')
    h=F.normalize(z,dim=-1)
    real=F.normalize(F.normalize(clean_support,dim=-1).reshape(6,5,160).mean(1),dim=-1)
    virtual=F.normalize(h[522:].reshape(12,6,5,160).mean(2),dim=-1)
    real_q=h[30:48].reshape(6,3,160).transpose(0,1).repeat(4,1,1)
    virtual_q=h[90:162].reshape(12,6,160)
    # The remaining 360 identities are distinct from the 72 enrolled profiles.
    # Rotate the omitted six of each 30 so every family has four background identities.
    outside=h[162:522].reshape(12,5,6,160)
    reserve=outside[:,[(index+j)%5 for j in range(4)]].reshape(12,24,160)
    k=torch.arange(6,device=z.device)
    side=((torch.arange(12,device=z.device)[:,None]+k)%6<3)[...,None]
    stats=[]
    for mask in (side,~side):
        gallery=torch.where(mask,real,virtual)
        enrolled=torch.where(mask,real_q,virtual_q)
        score=enrolled @ gallery.transpose(1,2)
        own=score.diagonal(dim1=1,dim2=2)
        wrong=score.masked_fill(torch.eye(6,device=z.device,dtype=torch.bool),-torch.inf).amax(-1)
        # The absent probe is evaluated against the complementary gallery below.
        alternate=torch.where(mask,virtual,real)
        absent=(enrolled@alternate.detach().transpose(1,2)).amax(-1)
        background=(reserve@gallery.detach().transpose(1,2)).amax(-1)
        hit=(own>wrong)&(own>=tau)&(absent<tau)
        real_hit=(hit & mask[...,0]).float().sum()/36
        proxy_hit=(hit & ~mask[...,0]).float().sum()/36
        # Overall class balance 1:1. Six role-changing and 24 other outsiders share the negative mass.
        pull=F.softplus(40*(tau-own)).mean()
        switch=F.softplus(40*(absent-tau)).mean()
        rest=F.softplus(40*(background-tau)).mean()
        stats.append(torch.stack((pull,switch,rest,real_hit,proxy_hit)))
    v=torch.stack(stats).mean(0)
    return .5*(v[0]+.2*v[1]+.8*v[2]),v.detach()


class Counterfactual:
    def __init__(self,plan,teacher,references):
        require(plan in PLANS.values() and (teacher is not None)==bool(plan[2]),
                'Teacher and counterfactual conditions differ')
        self.plan=plan
        self.references=references
        if teacher is not None:
            self.noisy=table(teacher,references.real)
            self.clean=table(teacher,references.clean)

    def step(self,reader,z,index,tau):
        _,wr,wk=self.plan
        batch=self.references
        s,a,_,g,_,_=batch.plan[index]
        clean=batch.mask[index]
        swap=keep=z.new_zeros(())
        stats=z.new_zeros(5)
        soft=z.new_zeros(3)
        if wr:
            support=z[:30] if clean else reader.features(batch.clean[s,a,:,g].flatten(0,1))
            swap,stats=roles(z,support,tau,index)
        if wk:
            ref=boundary.pack(self.noisy,batch.plan[index])
            if clean:
                ref=torch.cat((self.clean[s,a,:,g].flatten(0,1),ref[30:]))
            keep,soft=preserve(reader.classify_features(z[:48]),ref)
        loss=wr*swap+wk*keep
        return loss,torch.cat((z.new_tensor([tau]),stats,(wr*swap.detach())[None],
                               soft,(wk*keep.detach())[None]))

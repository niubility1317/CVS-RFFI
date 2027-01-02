"""A second 160-D open-set output. The classification forward is left untouched."""
import math

import numpy as np
import torch
from torch.nn import functional as F

from . import boundary, field_teacher, outsiders, relative, analytic_pool, membership, reciprocal, empirical, native_rejection
from .source import require
from .metrics import threshold
from .worker import array, tensor
from .synthetic import N, HELD, FRESH, score_features

PLANS={"r025":[0.0025,"spool"],"r100":[0.01,"spool"],"r400":[0.04,"spool"],"r1000":[0.1,"spool"],"rbare":[0.01,"none"],"rnear":[0.01,"snear"],"rperm":[0.01,"spermute"],"rstrong":[0.01,"shigh"]}
GUARD={'guard05': [0.01, 0.0005, 0, False], 'guard20': [0.01, 0.002, 0, False], 'guard60': [0.01, 0.006, 0, False], 'keep05': [0.01, 0.002, 0.0005, False], 'keep20': [0.01, 0.002, 0.002, False], 'flip20': [0.01, 0.002, 0.0005, True], 'lowref': [0.0025, 0.002, 0.0005, False], 'midref': [0.005, 0.002, 0.0005, False]}
ORIGINAL_PLANS=PLANS.copy()
ORIGINAL_ROWS=list(PLANS)
PROTECT={'p60a': [0.01, 0.006, 0, False, 0.0065], 'p60b': [0.01, 0.006, 0, False, 0.008], 'p60c': [0.01, 0.006, 0, False, 0.01], 'p45a': [0.01, 0.0045, 0, False, 0.0065], 'p45b': [0.01, 0.0045, 0, False, 0.008], 'p45c': [0.01, 0.0045, 0, False, 0.01], 's60a': [0.01, 0.006, 0.0001, False, 0.005], 's60b': [0.01, 0.006, 0.0002, False, 0.005]}
TIMED={45:GUARD,46:PROTECT}
ALL_GUARDS={k:v for group in TIMED.values() for k,v in group.items()}
PLANS.update({k:[v[0],'shigh'] for k,v in ALL_GUARDS.items()})


def real_pull(mode):
    return PROTECT[mode][4] if mode in PROTECT else .005

ROWS=list(PLANS)


def basis(w):
    require(w.shape==(6,160),'Expected original six-class head')
    return torch.linalg.qr(w.detach().float().T,mode='reduced').Q


def inject(z,r,q,amount):
    """Mix a unit reference residual orthogonal to z and all current class directions."""
    require(z.shape==r.shape and z.ndim==2 and z.shape[1]==160 and q.shape==(160,6) and
            0.<amount<1.,'Wrong feature or fraction')
    x=F.normalize(z.float(),dim=1)
    t=F.normalize(x-(x@q)@q.T,dim=1,eps=1.e-7)
    v=r.float()-(r.float()@q)@q.T
    v=F.normalize(v-(v*t).sum(1,keepdim=True)*t,dim=1,eps=1.e-7)
    return math.sqrt(1.-amount)*x+math.sqrt(amount)*v


def capture(reader,iq,amount,q=None):
    response=[]
    hook=reader.response_projection.register_forward_hook(lambda m,i,o:response.append(o))
    try:
        z=reader.features(iq)
    finally:
        hook.remove()
    require(len(response)==1,'Expected exactly one response')
    if q is None:
        q=basis(reader.core.id_backbone.cls_head.weight)
    return z,inject(z,response[0],q,amount)


def memory_bounded_open(reader, iq, amount):
    """Keep the entire episode for scoring, recompute only per-packet activations."""
    from torch.utils.checkpoint import checkpoint
    require(not reader.training, 'Auxiliary packets require fixed batch statistics')
    q = basis(reader.core.id_backbone.cls_head.weight)

    def chunk(x):
        # The training hook restores train() before the main backward pass.
        # Re-enter eval() on every recomputation, then restore the caller's mode.
        prior = reader.training
        if prior:
            reader.eval()
        try:
            return capture(reader, x, amount, q)[1]
        finally:
            if prior:
                reader.train()

    return torch.cat([checkpoint(chunk, x, use_reentrant=False) for x in iq.split(240)])


def guard_loss(z,tau,mode):
    _,wo,wk,flip=ALL_GUARDS[mode][:4]
    scores=field_teacher.geometry(z)
    known,outsiders=scores.chunk(2)
    if flip:
        # Reverse only the supervision assignment for three sibling pairs.
        mask=torch.arange(6,device=z.device)[:,None]%2==0
        known,outsiders=torch.where(mask,outsiders,known),torch.where(mask,known,outsiders)
    genuine=known.diagonal()
    eligible=(genuine==known.amax(1))
    unknown=outsiders.amax(1)
    above=40.*F.relu(unknown-tau).mean()
    below=40.*(F.relu(tau-genuine)*eligible).mean()
    return wo*above+wk*below,torch.stack((above,below,eligible.float().mean(),(unknown>=tau).float().mean())).detach()


class OpenEpisodes:
    def __init__(self,row,source,steps=666,*,clean_fifths=0,exposure=None,relative_weights=None,track=False,wave=None,member=None,scene_guard=None,pairs=None,empirical_plan=None,native_tau=None,pairing_plan=None,native_plan=None,support_plan=None,geometry=None,combination=None,role_plan=None,soft_teacher=None,screen=None,rank_plan=None,rank_teacher=None,switch_plan=None,many_plan=None,repeat_plan=None,h_plan=None,twenty_plan=None,stage_plan=None,noise=None,fine_plan=None,keep_plan=None):
        self.mode=row
        self.amount,self.teacher=PLANS[row]
        self.base=(boundary.BoundaryEpisodes('brepel',source,steps) if self.teacher=='none'
                   else field_teacher.FieldEpisodes(self.teacher,source,steps))
        if clean_fifths:
            from .mixed_reference import MixedReferences, clean_bank
            require(row in ('p60b','p60c') and steps==5550,'Clean supports require an E75 protected row')
            real=self.base.base
            clean=torch.utils.dlpack.from_dlpack(clean_bank(*source[:2])).to(real.real.device)
            self.base.base=MixedReferences(real,clean,clean_fifths)

        self.calibration=None
        self.history=[]
        if track:
            x,order=source[:2]
            require(row=='p60b' and order.shape==(15,6,70) and len(x)==6300 and steps==5550,
                    'Threshold tracking uses only labeled training data')
            self.calibration=x[order.ravel()]
        self.exposure=exposure
        self.outsiders=None
        if exposure is not None:
            require(row=='p60b' and steps==5550,'Direct exposure requires E75 p60b')
            count,n,_,_=exposure
            if count:
                real=self.base.base
                self.outsiders=outsiders.OutsiderBank(source,real.real,real.plan,n,count)

        self.relative_weights=relative_weights
        self.registration=None
        if relative_weights is not None and relative_weights[1]:
            self.registration=relative.Registration(self.outsiders,real.clean,real.mask)

        self.stage_plan=stage_plan
        if stage_plan is not None:
            require(twenty_plan is None, 'Only one enrollment task per student')
            twenty_plan=[True,stage_plan[1]]
        self.twenty_plan=twenty_plan
        if twenty_plan is not None:
            require(rank_plan is None and switch_plan is None and many_plan is None and repeat_plan is None
                    and h_plan is None and role_plan is not None and track and screen is not None
                    and clean_fifths==2 and native_tau is not None, 'Use K20 on screened ground episodes only')
        self.keep_plan=keep_plan
        if keep_plan is not None:
            require(twenty_plan==[False,True] and stage_plan is None and noise is None and fine_plan is None,
                    'Only the complete cross-receiver K20 comparison is supported')
        self.fine_plan=fine_plan
        if fine_plan is not None:
            require(h_plan==[False,False] and twenty_plan is None and stage_plan is None and noise is None,
                    'Individual virtual matching requires the HPool episode')
        self.h=None
        if h_plan is not None:
            from .harmonic_open import Objective
            require(rank_plan is None and switch_plan is None and many_plan is None and repeat_plan is None
                    and role_plan is not None and track and screen is not None and clean_fifths==2 and native_tau is not None,
                    'Use only the matched screened episodes for the H objective')
            self.h=Objective(h_plan)
        if repeat_plan is not None:
            require(rank_plan is None and switch_plan is None and many_plan is None and role_plan is not None
                    and screen is not None and clean_fifths==2 and native_tau is not None,
                    'Only the unchanged screened training episodes may rotate')
        self.many_plan=many_plan
        if many_plan is not None:
            from .many_radio import PLANS as MANY
            require(many_plan in MANY.values() and rank_plan is None and switch_plan is None
                    and role_plan is not None and screen is not None and clean_fifths==2 and native_tau is not None,
                    'Only the screened native multi-radio task')
        self.switch_plan=switch_plan
        if switch_plan is not None:
            from .matched_switch import PLANS as SWITCHES
            require(switch_plan in SWITCHES.values() and rank_plan is None and role_plan is not None
                    and screen is not None and clean_fifths==2 and native_tau is not None,
                    'Only full mixed-reference native episodes')
        self.conditional=None
        if rank_plan is not None:
            from .conditional_rank import Episode
            require(role_plan is not None and screen is not None and screen.plan[2]==1/16,
                    'Expected a screened source rank experiment')
            self.conditional=Episode(rank_plan,rank_teacher,self.base.base)
        self.open_scale=screen.plan[2] if screen is not None else None
        self.exchange=None
        self.fixed_native=native_tau
        if role_plan is not None:
            from .counterfactual import Counterfactual
            require(combination==[0,1] and member==membership.PLANS['pre162'],
                    'Real and virtual exchange requires original pOwn54 and native brepel')
            self.exchange=Counterfactual(role_plan,soft_teacher,self.base.base)
        self.combination=combination
        if combination is not None:
            from . import brepel_pown
            require(combination in brepel_pown.PLANS.values() and member==membership.PLANS['pre162']
                    and scene_guard==[.054,0] and track and native_tau is not None
                    and clean_fifths==2 and empirical_plan is None and pairs is None,
                    'Expected pOwn54 and the frozen native boundary')
        self.native_plan=native_plan
        self.geometry=geometry
        if geometry is not None:
            require(support_plan is not None and native_plan is not None,'Missing original support task')
        self.mixed_real=None
        self.support_plan=support_plan
        if support_plan is not None:
            from . import support_channels
            require(support_plan in support_channels.PLANS.values() and pairing_plan==[support_plan[0],1,0]
                    and native_plan==[support_plan[2],.054] and empirical_plan==empirical.PLANS['txPair']
                    and clean_fifths==2, 'Incorrect mixed-gallery enrollment')
            if support_plan[1]=='both':
                self.mixed_real=support_channels.real_support(source,real.real.device)
        elif native_plan is not None:
            require(empirical_plan==empirical.PLANS['txPair'] and pairing_plan==['phaseSpread',1,0]
                    and native_plan in native_rejection.PLANS.values(),'Expected fullRandG source task')
        self.empirical_plan=empirical_plan
        self.native_tau=native_tau
        if empirical_plan is not None:
            require(track and member and scene_guard and native_tau is not None and pairs is None,
                    'Unmatched empirical training')
        self.scene_guard=scene_guard
        self.member=member
        if member is not None:
            require(relative_weights is not None and not relative_weights[1] and wave is None,
                    'Unexpected second gallery')
            use_mixed=support_plan is not None and support_plan[1]!='original'
            self.outsiders=membership.Bank(source,self.outsiders,self.base.base.mask,member,empirical_plan,pairing_plan,use_mixed,
                                             stable_fraction=combination[0] if combination is not None else 0,
                                             role_plan=role_plan,screen=screen,screen_tau=native_tau,
                                             same_scene=bool(switch_plan and switch_plan[0]),repeat_plan=repeat_plan,twenty_plan=twenty_plan,staged=stage_plan is not None,blind=noise)
            if support_plan is not None:
                count=steps-int(self.outsiders.mask.sum())
                self.outsiders.info.update(reference_policy=support_plan[1],
                    mixed_virtual_visits=count*360 if use_mixed else 0,
                    mixed_real_visits=count*30 if self.mixed_real is not None else 0)

        self.pairs=pairs
        if pairs is not None:
            require(member is not None and wave is None and scene_guard is None,'Unmatched paired experiment')
            self.paired_bank=reciprocal.Bank(steps,self.base.base.real.device,pairs[-1])

        self.wave=wave
        self.analytic=None
        if wave is not None:
            self.analytic=analytic_pool.Bank(steps,self.base.base.real.device,wave[-1])

    def current_threshold(self,reader,i,initial):
        if self.calibration is None:
            return initial
        if i%222==0:
            require(len(self.history)==i//222,'Inconsistent training step in L calibration')
            if i==0:
                value=initial
            else:
                require(not reader.training,'L calibration requires frozen batch normalization')
                native,opened,_=extract(reader,self.calibration,self.mode)
                if self.empirical_plan is not None or self.exchange is not None:
                    self.native_tau=threshold(array(native).reshape(15,6,70,160))
                value=threshold(array(opened).reshape(15,6,70,160))
            if self.h is not None and self.h.branch:
                self.h.calibrate(reader,self.calibration)
            self.history.append(float(value))
        return self.history[-1]

    def step(self,reader,i,tau):
        original_tau=tau
        tau=self.current_threshold(reader,i,tau)
        if self.teacher=='none':
            _,z=capture(reader,self.base.batch(i),self.amount)
            extra,h=boundary.boundary_loss(z,'brepel',tau)
            return extra,torch.cat((h[:3],h[4:6],h.new_zeros(4),h[-1:]))
        iq,teacher=self.base.batch(i)
        if self.mixed_real is not None and not self.base.base.mask[i]:
            scene,a,_,g,_,_=self.base.base.plan[i]
            iq=torch.cat((self.mixed_real[scene,a,:,g].flatten(0,1),iq[30:]))
        if self.outsiders is not None:
            iq=torch.cat((iq,self.outsiders.batch(i)))
        if self.registration is not None:
            iq=torch.cat((iq,self.registration.batch(i)))
        if self.pairs is not None:
            z=memory_bounded_open(reader,iq,self.amount)
        elif self.h is not None and self.h.branch:
            (native,z),branches=self.h.views(reader,iq,lambda:capture(reader,iq,self.amount))
        else:
            native,z=capture(reader,iq,self.amount)
        extra,h=field_teacher.loss(z[:90],teacher,self.teacher,tau,pull_weight=real_pull(self.mode))
        if self.mode in ALL_GUARDS:
            term,detail=guard_loss(z[48:90],original_tau,self.mode)
            extra=extra+term
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.exposure is not None:
            detail=h.new_zeros(len(outsiders.COLUMNS))
            if self.outsiders is not None:
                loss,detail=outsiders.objective(z[:90+self.exposure[0]],tau,*self.exposure[2:])
                extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.relative_weights is not None:
            active=z if self.member is None else z[:522]
            loss,detail=relative.objective(active,tau,self.relative_weights)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.member is not None:
            index=self.outsiders.paired_index
            partners=None if index is None else index[i]
            loss,detail=membership.objective(z,tau,self.member,self.outsiders.mask[i],partners)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.scene_guard is not None:
            loss,detail=membership.scene_guard(z,tau,self.scene_guard,self.outsiders.mask[i])
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.combination is not None:
            from .brepel_pown import native_loss
            loss,detail=native_loss(reader,native,self.base.base,i,self.fixed_native,self.combination[1])
            if self.open_scale is not None:
                from .profile_screen import balance
                extra,audit=balance(extra,loss,native,i,self.open_scale)
                detail=torch.cat((detail,audit))
            else:
                extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.exchange is not None:
            loss,detail=self.exchange.step(reader,native,i,self.native_tau)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.twenty_plan is not None:
            if self.keep_plan is not None:
                from .keep_correct import step
                loss,detail=step(self.outsiders.twenty,reader,iq,native,i,self.native_tau,self.keep_plan)
            elif self.stage_plan is not None:
                from .stage_harmonic import step
                loss,detail=step(self.outsiders.twenty,reader,native,i,self.native_tau,self.stage_plan[0])
            else:
                loss,detail=self.outsiders.twenty.step(reader,native,i,self.native_tau)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.h is not None:
            loss,detail=self.h.compute(native,self.native_tau,branches if self.h.branch else ())
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.fine_plan is not None:
            from .fine_identity import objective as match_individual
            loss,detail=match_individual(native,reader.core.id_backbone.cls_head.weight,self.fine_plan)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.many_plan is not None:
            from .many_radio import objective as many_loss
            loss,detail=many_loss(native,self.many_plan)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.switch_plan is not None:
            from .matched_switch import objective as switch_loss
            loss,detail=switch_loss(native,self.native_tau,self.switch_plan)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.conditional is not None:
            loss,detail=self.conditional.step(native,i,self.native_tau)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.empirical_plan is not None:
            loss,detail=empirical.objective(native,self.native_tau,self.empirical_plan,partners)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.native_plan is not None:
            loss,detail=native_rejection.objective(native,self.native_tau,self.native_plan,self.support_plan is not None)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.geometry is not None:
            loss,detail=self.geometry.loss(iq[:48],native[:48])
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.pairs is not None:
            pz=memory_bounded_open(reader,self.paired_bank.batch(i),self.amount)
            loss,detail=reciprocal.objective(pz,tau,self.pairs)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        if self.analytic is not None:
            _,wz=capture(reader,self.analytic.batch(i),self.amount)
            loss,detail=analytic_pool.objective(wz,tau,self.wave)
            extra=extra+loss
            h=torch.cat((h[:-1],detail,extra.detach().reshape(1)))
        return extra,h


@torch.no_grad()
def extract(reader,iq,row,check=False):
    amount=PLANS[row][0]
    q=basis(reader.core.id_backbone.cls_head.weight)
    batches=[]
    for i in range(0,len(iq),128):
        x=tensor(iq[i:i+128])
        z,mixed=capture(reader,x,amount,q)
        logits=reader.classify_features(z)
        if check:
            require(torch.equal(logits,reader.classify_features(reader.features(x))),
                    'Default logits changed during capture')
        batches.append((z,mixed,logits))
    native,opened,logits=[torch.cat(group) for group in zip(*batches)]
    err=(opened@q-math.sqrt(1.-amount)*(F.normalize(native,dim=1)@q)).abs().max()
    norm_err=(opened.norm(dim=1)-1.).abs().max()
    require(bool(torch.isfinite(logits).all()) and float(err)<1.e-4 and float(norm_err)<1.e-4,
            'Nonfinite classifier or projection failed')
    return native,opened,logits


def write_pair(out,row,reader,iq,name):
    native,opened,_=extract(reader,iq,row)
    for key,v in [('',native),('open_',opened)]:
        with (out/f'virtual_{key}{name}.npy').open('xb') as f:
            np.save(f,array(v).reshape(6,N,11,160))


def score_pair(out,freeze):
    threshold=freeze['thresholds']['open']
    def read_scores(name,sd):
        x=np.load(out/f'virtual_open_{name}.npy',allow_pickle=False)
        return score_features(x,threshold,sd)
    extra=dict(student=read_scores('unseen',HELD),fresh={})
    for sd in FRESH:
        extra['fresh'][str(sd)]={group:read_scores(f'{group}_{sd}',sd)
                                 for group in ('student','clean_student')}
    return extra

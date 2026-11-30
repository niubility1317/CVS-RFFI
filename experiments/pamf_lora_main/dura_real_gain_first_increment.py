"""Carry an independently learned first-stage increment to a frozen output anchor."""

from copy import deepcopy
from time import monotonic
from typing import NamedTuple

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_first_stage as early
from experiments.pamf_lora_main import dura_real_gain_native_conditioning as native
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_dual_views import frozen_recovery, update
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error
from experiments.pamf_r46_cuda_graph.program import StaticAction, weighted_map
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


STEPS = 2400
WISIG_PER_DOMAIN = 800
WISIG_NAMESPACE = 'wisig-first-increment-2450-source-v1'


class FirstStageContext(NamedTuple):
    features: torch.Tensor
    innovation: torch.Tensor
    old_prior: torch.Tensor
    old_map: torch.Tensor
    backprojection: torch.Tensor


@torch.no_grad()
def first_context(reference, observed, received, coarse, action, variance, logvar):
    initial = complex_iq(coarse)
    innovation = action.adjoint(observed-action(initial))
    feature = pair(innovation)
    feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
    features = torch.cat((received,coarse,coarse,feature,logvar),dim=1)
    old_prior = complex_iq(coarse+SCALE*reference(features))
    old_map = reused_map(action,old_prior,initial,variance[:,None],innovation)
    return FirstStageContext(features,innovation,old_prior,old_map,action.adjoint(observed-action(old_map)))


def apply_first(learned, coarse, action, variance, context):
    new_prior = complex_iq(coarse+SCALE*learned(context.features))
    new_map = reused_map(action,new_prior,complex_iq(coarse),variance[:,None],context.innovation)
    return new_map,new_prior-context.old_prior


def lora_features(legacy, physical, learned, raw):
    from experiments.pamf_lora_main.w24_native_dura import capture_scale

    anchor,_,coordinate = native.lora_coordinates(legacy,raw)
    scale = capture_scale(raw)
    observed = raw/scale
    received = pair(observed)
    coarse,action,variance = physical.estimate(received)
    context = first_context(physical.priors[0],observed,received,coarse,action,variance,
                            early.variance_feature(variance,raw.shape[-1]))
    old = context.old_map
    new,prior_difference = apply_first(learned,coarse,action,variance,context)
    # The signed gain is bounded by 0.5, so twice the difference permits
    # transferring up to one full first-stage increment before the packet cap.
    def align(value):
        return (value*scale).unflatten(-1,(8,1024))/coordinate

    inputs = (anchor,align(2*(new-old)),align(context.backprojection),align(prior_difference),coordinate)
    return inputs,(new*scale,old*scale)


@torch.no_grad()
def wisig_context(model, observed):
    received=pair(observed)
    coarse,action,variance=model.frozen.estimate(received)
    logvar=early.variance_feature(variance,observed.shape[-1])
    context=first_context(model.prior[0],observed,received,coarse,action,variance,logvar)
    return coarse,action,variance,context


def wisig_features(state, learned, *, anchor):
    coarse,action,variance,context=state
    new,prior_difference=apply_first(learned,coarse,action,variance,context)
    inputs=(anchor,(2*(new-context.old_map))[:,None],context.backprojection[:,None],prior_difference[:,None],1.)
    return inputs,(new,context.old_map)


@torch.no_grad()
def wisig_original_from_context(model, observed, state):
    """Complete the unmodified R17 updates using the already computed R02/R07."""
    coarse,action,variance,context=state
    expanded=variance[:,None].expand_as(observed.real)
    current=weighted_map(action,observed,context.old_prior,expanded,initial=complex_iq(coarse))
    received=pair(observed)
    logvar=early.variance_feature(variance,observed.shape[-1])
    for core in model.prior[1:]:
        innovation=pair(action.adjoint(observed-action(current)))
        innovation=innovation/(innovation.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior=complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),innovation,logvar),dim=1)))
        current=weighted_map(action,observed,prior,expanded,initial=current)
    if not bool((torch.isfinite(variance)&(variance>0)).all() & torch.isfinite(current).all()):
        raise ValueError('Finite original R17 state and positive variance required')
    return current


@torch.no_grad()
def wisig_state_cache(model, waves):
    """Save source-only, frozen R02/R07 and first-MAP features across visits."""
    contexts=[]
    for samples in waves.split(128):
        coarse,action,variance,context=wisig_context(model,samples)
        contexts.append((coarse,action.kernel,action.main,action.image,variance,*context))
    fields=tuple(torch.cat(fragments) for fragments in zip(*contexts,strict=True))

    def select(rows):
        coarse,kernel,main,image,variance,*context=(field.index_select(0,rows) for field in fields)
        return coarse,StaticAction(kernel,main,image),variance,FirstStageContext(*context)

    return select


def optimizer_for(learned,gain):
    return torch.optim.AdamW([dict(params=learned.parameters(),lr=2e-5),dict(params=gain.parameters(),lr=2e-4)],
                             weight_decay=1e-4)


@torch.no_grad()
def lora_reference_cache(batch, aperture, reader, steps, domains):
    reference,features=[],[]
    for start in range(1,steps+1,8):
        steps_in_batch=np.arange(start,min(start+8,steps+1))
        clean=aperture(batch(steps_in_batch,clean_only=True))
        reference.append(torch.complex(clean[:,:,0],clean[:,:,1]).flatten(1))
        features.append(reader(clean)[1])
    return tuple(torch.cat(items).unflatten(0,(steps,domains)) for items in (reference,features))


def lora_objective(legacy, physical, learned, gain, clean, observed, aperture, reader, *, reference=None, verify=False):
    features,(new,old)=lora_features(legacy,physical,learned,torch.cat((observed,clean)))
    proposed,preserved=gain(*features).chunk(2)
    observed_anchor,clean_anchor=features[0].chunk(2)
    if verify:
        torch.testing.assert_close(new,old,rtol=0.,atol=0.)
        torch.testing.assert_close(proposed,observed_anchor,rtol=0.,atol=0.)
    if reference is None:
        clean_ap,proposed_ap=aperture(torch.cat((clean,proposed))).chunk(2)
        with torch.no_grad():
            clean_feature=reader(clean_ap)[1]
        x=torch.complex(clean_ap[:,:,0],clean_ap[:,:,1]).flatten(1)
    else:
        x,clean_feature=reference
        proposed_ap=aperture(proposed)
    feature_loss=1.-F.cosine_similarity(reader(proposed_ap)[1],clean_feature,dim=-1,eps=1e-6).mean()
    y=torch.complex(proposed_ap[:,:,0],proposed_ap[:,:,1]).flatten(1)
    return (2*feature_loss+.25*packet_error(y,x).mean()
            +2*early.waveform_risk(new[:len(clean)],clean,local_nonlinear_features(clean))
            +4*packet_error(preserved,clean_anchor).mean())


def lora_prediction_arms(reader, candidate, anchor):
    return reader(torch.cat((candidate,anchor))).reshape(2,len(candidate))


def fit_lora(rt, gain, rng, seed, *, smoke):
    physical,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=STEPS,strong_seed=seed)
    physical.eval().requires_grad_(False)
    learned=deepcopy(physical.priors[0]).requires_grad_(True)
    params=[*learned.parameters(),*gain.parameters()]
    optimizer=optimizer_for(learned,gain)
    cache=lora_reference_cache(batch,aperture,reader,1 if smoke else STEPS,domains)
    started=monotonic()
    checks={1:(learned,),2:(gain,)}
    for step in range(1,3 if smoke else STEPS+1):
        index=1 if smoke else step
        clean,observed=batch(index)
        targets=tuple(t[index-1] for t in cache)
        loss=lora_objective(legacy,physical,learned,gain,clean,observed,aperture,reader,
                            reference=targets,verify=step==1)
        update(step,'lora',loss,optimizer,params,checks.get(step,()))
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('Expected frozen legal E104 features')
    frozen=sum(p.numel() for model in (physical,legacy) for p in model.parameters())
    return learned,count,domains,started,frozen


def fit_wisig(rt, gain, rng, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,reference,physical,reader=wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig first-stage increment source fit is classifier-free')
    steps,per_group=(2,1) if smoke else (STEPS,WISIG_PER_DOMAIN)
    clean,observed,groups=cue.wisig_routed_source(rt,source,allowed,rng,count=per_group,namespace=WISIG_NAMESPACE,
                                               parallel=not smoke)
    base_received,base_clean=frozen_recovery(reference,(observed,clean))
    orders=np.stack([np.concatenate([rng.permutation(per_group) for _ in range(steps//per_group)])+per_group*i
                     for i in range(groups)],axis=1)
    model=physical.r17.eval().requires_grad_(False)
    select=wisig_state_cache(model,torch.cat((observed,clean)))
    learned=deepcopy(model.prior[0]).requires_grad_(True)
    params=[*learned.parameters(),*gain.parameters()]
    optimizer=optimizer_for(learned,gain)
    started=monotonic()
    checks={1:(learned,),2:(gain,)}
    for step in range(1,steps+1):
        rows=torch.tensor(orders[step-1].tolist(),device=DEVICE,dtype=torch.long)
        x=clean.index_select(0,rows)
        clean_anchor=base_clean.index_select(0,rows)
        expected=torch.cat((base_received.index_select(0,rows),clean_anchor))
        state=select(torch.cat((rows,rows+len(clean))))
        features,(new,old)=wisig_features(state,learned,anchor=expected)
        if step==1:
            torch.testing.assert_close(new,old,rtol=0.,atol=0.)
            torch.testing.assert_close(gain(*features)[:len(x)],expected[:len(x)],rtol=0.,atol=0.)
        loss=wisig_objective(gain,features,new,x,clean_anchor)
        update(step,'wisig',loss,optimizer,params,checks.get(step,()))
    return learned,len(clean),groups,started,sum(p.numel() for p in model.parameters())


def wisig_objective(gain, features, new, clean, clean_anchor):
    fused,preserved=gain(*features).chunk(2)
    signature=local_nonlinear_features(clean)
    return (early.waveform_risk(fused,clean,signature)+2*early.waveform_risk(new[:len(clean)],clean,signature)
            +4*packet_error(preserved,clean_anchor).mean())

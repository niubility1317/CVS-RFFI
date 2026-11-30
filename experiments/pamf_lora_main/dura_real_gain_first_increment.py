"""Carry an independently learned first-stage increment to a frozen output anchor."""

from copy import deepcopy
from time import monotonic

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
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


STEPS = 2400
WISIG_PER_DOMAIN = 800
WISIG_NAMESPACE = 'wisig-first-increment-2450-source-v1'


def first_pair(reference, learned, observed, received, coarse, action, variance, logvar):
    """Compute the two first MAP updates with one common receive estimate."""
    initial = complex_iq(coarse)
    innovation = action.adjoint(observed-action(initial))
    feature = pair(innovation)
    feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
    features = torch.cat((received,coarse,coarse,feature,logvar),dim=1)
    with torch.no_grad():
        old_prior = complex_iq(coarse+SCALE*reference(features))
        old_map = reused_map(action,old_prior,initial,variance[:,None],innovation)
    new_prior = complex_iq(coarse+SCALE*learned(features))
    new_map = reused_map(action,new_prior,initial,variance[:,None],innovation)
    return old_map,new_map,new_prior-old_prior


def lora_features(legacy, physical, learned, raw):
    from experiments.pamf_lora_main.w24_native_dura import capture_scale

    anchor,_,coordinate = native.lora_coordinates(legacy,raw)
    scale = capture_scale(raw)
    observed = raw/scale
    received = pair(observed)
    coarse,action,variance = physical.estimate(received)
    old,new,prior_difference = first_pair(physical.priors[0],learned,observed,received,coarse,action,variance,
                                         early.variance_feature(variance,raw.shape[-1]))
    innovation = action.adjoint(observed-action(old))
    # The signed gain is bounded by 0.5, so twice the difference permits
    # transferring up to one full first-stage increment before the packet cap.
    def align(value):
        return (value*scale).unflatten(-1,(8,1024))/coordinate

    inputs = (anchor,align(2*(new-old)),align(innovation),align(prior_difference),coordinate)
    return inputs,(new*scale,old*scale)


def wisig_features(model, learned, observed, *, anchor):
    received=pair(observed)
    coarse,action,variance=model.frozen.estimate(received)
    logvar=early.variance_feature(variance,observed.shape[-1])
    old,new,prior_difference=first_pair(model.prior[0],learned,observed,received,coarse,action,variance,logvar)
    innovation=action.adjoint(observed-action(old))
    inputs=(anchor,(2*(new-old))[:,None],innovation[:,None],prior_difference[:,None],1.)
    return inputs,(new,old)


def optimizer_for(learned,gain):
    return torch.optim.AdamW([dict(params=learned.parameters(),lr=2e-5),dict(params=gain.parameters(),lr=2e-4)],
                             weight_decay=1e-4)


def fit_lora(rt, gain, rng, seed, *, smoke):
    physical,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=STEPS,strong_seed=seed)
    physical.eval().requires_grad_(False)
    learned=deepcopy(physical.priors[0]).requires_grad_(True)
    params=[*learned.parameters(),*gain.parameters()]
    optimizer=optimizer_for(learned,gain)
    started=monotonic()
    checks={1:(learned,),2:(gain,)}
    for step in range(1,3 if smoke else STEPS+1):
        clean,observed=batch(1 if smoke else step)
        features,(new,old)=lora_features(legacy,physical,learned,torch.cat((observed,clean)))
        proposed,preserved=gain(*features).chunk(2)
        observed_anchor,clean_anchor=features[0].chunk(2)
        if step==1:
            torch.testing.assert_close(new,old,rtol=0.,atol=0.)
            torch.testing.assert_close(proposed,observed_anchor,rtol=0.,atol=0.)
        ref,got=aperture(torch.cat((clean,proposed))).chunk(2)
        with torch.no_grad():
            clean_feature=reader(ref)[1]
        feature_loss=1.-F.cosine_similarity(reader(got)[1],clean_feature,dim=-1,eps=1e-6).mean()
        x,y=[torch.complex(a[:,:,0],a[:,:,1]).flatten(1) for a in (ref,got)]
        loss=(2*feature_loss+.25*packet_error(y,x).mean()
              +2*early.waveform_risk(new[:len(clean)],clean,local_nonlinear_features(clean))
              +4*packet_error(preserved,clean_anchor).mean())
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
    clean,observed,groups=cue.wisig_routed_source(rt,source,allowed,rng,count=per_group,namespace=WISIG_NAMESPACE)
    base_received,base_clean=frozen_recovery(reference,(observed,clean))
    orders=np.stack([np.concatenate([rng.permutation(per_group) for _ in range(steps//per_group)])+per_group*i
                     for i in range(groups)],axis=1)
    model=physical.r17.eval().requires_grad_(False)
    learned=deepcopy(model.prior[0]).requires_grad_(True)
    params=[*learned.parameters(),*gain.parameters()]
    optimizer=optimizer_for(learned,gain)
    started=monotonic()
    checks={1:(learned,),2:(gain,)}
    for step in range(1,steps+1):
        rows=torch.tensor(orders[step-1].tolist(),device=DEVICE,dtype=torch.long)
        x,y=clean.index_select(0,rows),observed.index_select(0,rows)
        clean_anchor=base_clean.index_select(0,rows)
        expected=torch.cat((base_received.index_select(0,rows),clean_anchor))
        features,(new,old)=wisig_features(model,learned,torch.cat((y,x)),anchor=expected)
        fused,preserved=gain(*features).chunk(2)
        if step==1:
            torch.testing.assert_close(new,old,rtol=0.,atol=0.)
            torch.testing.assert_close(fused,expected[:len(x)],rtol=0.,atol=0.)
        signature=local_nonlinear_features(x)
        loss=(early.waveform_risk(fused,x,signature)+2*early.waveform_risk(new[:len(x)],x,signature)
              +4*packet_error(preserved,clean_anchor).mean())
        update(step,'wisig',loss,optimizer,params,checks.get(step,()))
    return learned,len(clean),groups,started,sum(p.numel() for p in model.parameters())

"""Train the shared gain against independent observations of each legal source packet."""

from pathlib import Path
from time import monotonic

import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_native_conditioning as method
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


STEPS = 1200
WISIG_PER_DOMAIN = 600
WISIG_NAMESPACE = 'wisig-paired-view-real-gain-2450-source-v1'


def robust_view_risk(left, right):
    return (.25*(left+right)+.5*torch.maximum(left,right)).mean()


def update(step, dataset, loss, optimizer, params, modules):
    optimizer.zero_grad(set_to_none=True)
    if not bool(loss.isfinite()):
        raise FloatingPointError('Nonfinite source conditioned-gain loss')
    loss.backward()
    for module in modules:
        if not any(p.grad is not None and bool((p.grad!=0).any()) for p in module.parameters()):
            raise ValueError('Expected nonzero actual source update through each new component')
    norm = torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True)
    optimizer.step()
    if step<=2 or step%80==0:
        print('PAIRED_SOURCE_STEP',dataset,step,float(loss.detach()),float(norm),flush=True)


def fit_lora(rt, gain, rng, seed, *, smoke):
    physical,legacy,_,batch,aperture,reader,_,count,domains = cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=STEPS,strong_seed=seed,views=2)
    physical.eval().requires_grad_(False)
    params = list(gain.parameters())
    optimizer = torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    started = monotonic()
    for step in range(1,2 if smoke else STEPS+1):
        clean,left,right = batch(step)
        inputs = method.lora_features(legacy,physical,torch.cat((left,right,clean)))
        first,second,clean_out = gain(*inputs).chunk(3)
        clean_base = inputs[0].chunk(3)[2]
        if step==1:
            torch.testing.assert_close(first,inputs[0].chunk(3)[0],rtol=0.,atol=0.)
        reference,first_ap,second_ap = aperture(torch.cat((clean,first,second))).chunk(3)
        with torch.no_grad():
            clean_feature = reader(reference)[1]
        f1,f2 = reader(torch.cat((first_ap,second_ap)))[1].chunk(2)
        feature_distance = [1.-F.cosine_similarity(f,clean_feature,dim=-1,eps=1e-6) for f in (f1,f2)]
        x,y1,y2 = [torch.complex(a[:,:,0],a[:,:,1]).flatten(1) for a in (reference,first_ap,second_ap)]
        consistency = (local_nonlinear_features(y1)-local_nonlinear_features(y2)).square().mean()
        loss = (2*robust_view_risk(*feature_distance)+.5*consistency
                +.25*robust_view_risk(packet_error(y1,x),packet_error(y2,x))
                +4*packet_error(clean_out,clean_base).mean())
        update(step,'lora',loss,optimizer,params,(gain,) if step==1 else ())
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('The source E104 feature teacher must stay frozen')
    frozen = sum(p.numel() for model in (physical,legacy) for p in model.parameters())
    return None,count,domains,started,frozen


def wisig_features(model, raw):
    """Full R17 trajectory with the same input, solver and frozen receive action."""
    received = pair(raw)
    coarse,action,native = model.frozen.estimate(received)
    current = complex_iq(coarse)
    logvar = (native.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,raw.shape[-1])
    for step, core in enumerate(model.prior):
        innovation = action.adjoint(raw-action(current))
        feature = pair(innovation)
        feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        prior = complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
        current = reused_map(action,prior,current,native[:,None],innovation)
        if step==0:
            first=current
    innovation = action.adjoint(raw-action(current))
    return current,(raw-complex_iq(coarse))[:,None],innovation[:,None],(current-first)[:,None],1.


def wisig_pairs(rt, source, allowed, rng, *, count):
    from experiments.pamf_lora_main.dura_real_gain_multiview_source import SOURCE_SCENES, source_routed_view

    indices,groups = cue.wisig_source_positions(rt,source,allowed,rng,count=count)
    scenes=len(SOURCE_SCENES)
    routes=np.arange(len(indices))%scenes
    project=Path(rt['project'])
    left = source_routed_view(project,source,indices,routes,namespace=WISIG_NAMESPACE+'/first')
    right = source_routed_view(project,source,indices,(routes+scenes//2)%scenes,namespace=WISIG_NAMESPACE+'/second')
    return (as_complex(source[indices]),as_complex(left),as_complex(right)),groups


@torch.no_grad()
def frozen_recovery(restore, waves):
    return tuple(torch.cat([restore(packets) for packets in wave.split(256)]) for wave in waves)


def fit_wisig(rt, gain, rng, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader = wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('WiSig fit must stay classifier-free')
    count = 1 if smoke else WISIG_PER_DOMAIN
    steps = 1 if smoke else STEPS
    waves,domains = wisig_pairs(rt,source,allowed,rng,count=count)
    anchors = frozen_recovery(anchor,waves)
    if any(not bool(x.isfinite().all()) for x in anchors):
        raise FloatingPointError('Nonfinite original R17 source anchors')
    order=np.stack([np.concatenate([rng.permutation(count) for _ in range(steps//count)])+count*i
                    for i in range(domains)],axis=1)
    student = physical.r17.eval().requires_grad_(False)
    student.prior.requires_grad_(True)
    gain_params,prior_params = list(gain.parameters()),list(student.prior.parameters())
    optimizer = torch.optim.AdamW([dict(params=prior_params,lr=2e-5),dict(params=gain_params,lr=2e-4)],
                                  weight_decay=1e-4)
    started = monotonic()
    for step in range(1,steps+1):
        rows=torch.tensor(order[step-1].tolist(),device=DEVICE,dtype=torch.long)
        clean,left,right = (x.index_select(0,rows) for x in waves)
        base_clean,base_l,base_r = (x.index_select(0,rows) for x in anchors)
        inputs = wisig_features(student,torch.cat((left,right,clean)))
        first,second,clean_out = gain(*inputs).chunk(3)
        if step==1:
            expected=torch.cat((base_l,base_r,base_clean))
            torch.testing.assert_close(inputs[0],expected,rtol=3e-4,atol=5e-6)
            torch.testing.assert_close(first,inputs[0].chunk(3)[0],rtol=0.,atol=0.)
        target, f1, f2 = (local_nonlinear_features(v) for v in (clean,first,second))
        feature = robust_view_risk((f1-target).square().mean((1,2)),(f2-target).square().mean((1,2)))
        consistency = (f1-f2).square().mean()
        risk_l,risk_r = packet_error(first,clean),packet_error(second,clean)
        regret = robust_view_risk((risk_l-packet_error(base_l,clean)).relu(),(risk_r-packet_error(base_r,clean)).relu())
        loss = (robust_view_risk(risk_l,risk_r)+feature+.5*consistency+.5*regret
                +4*packet_error(clean_out,base_clean).mean())
        update(step,'wisig',loss,optimizer,[*prior_params,*gain_params],(student.prior,gain) if step==1 else ())
    frozen = sum(p.numel() for p in student.frozen.parameters())
    return student.prior,len(waves[0]),domains,started,frozen

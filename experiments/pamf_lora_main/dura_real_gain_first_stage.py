"""Use first-prior physical evidence and early source supervision."""

from time import monotonic
import numpy as np
import torch
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main import dura_real_gain_native_conditioning as method
from experiments.pamf_lora_main.dura_real_gain_cue import local_nonlinear_features
from experiments.pamf_lora_main.dura_real_gain_dual_views import frozen_recovery, update
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE
from experiments.pamf_lora_main.dura_real_gain_spectral_prior import packet_error
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair


STEPS = {'lora':1200,'wisig':1600}
WISIG_PER_DOMAIN = 800
WISIG_NAMESPACE = 'wisig-first-map-supervision-2450-source-v1'


def stage(core, current, observed, received, coarse, action, variance, logvar):
    innovation = action.adjoint(observed-action(current))
    feature = pair(innovation)
    feature = feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
    prior = complex_iq(coarse+SCALE*core(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
    return prior,reused_map(action,prior,current,variance[:,None],innovation)


def variance_feature(variance, length):
    return (variance.log().clamp(-16,4)/8)[:,None,None].expand(-1,1,length)


@torch.no_grad()
def lora_features(legacy, physical, raw):
    from experiments.pamf_lora_main.w24_native_dura import capture_scale

    anchor,residual,coordinate = method.lora_coordinates(legacy,raw)
    scale = capture_scale(raw)
    observed=raw/scale
    received=pair(observed)
    coarse,action,variance=physical.estimate(received)
    base=complex_iq(coarse)
    prior,first=stage(physical.priors[0],base,observed,received,coarse,action,variance,
                      variance_feature(variance,raw.shape[-1]))
    innovation=action.adjoint(observed-action(first))*scale
    evidence=(prior-base)*scale
    return (anchor,residual,innovation.unflatten(-1,(8,1024))/coordinate,
            evidence.unflatten(-1,(8,1024))/coordinate,coordinate)


def wisig_features(model, observed, *, only_first=False):
    received=pair(observed)
    coarse,action,variance=model.frozen.estimate(received)
    base=complex_iq(coarse)
    logvar=variance_feature(variance,observed.shape[-1])
    prior1,first=stage(model.prior[0],base,observed,received,coarse,action,variance,logvar)
    if only_first:
        return first
    current=first
    for core in model.prior[1:]:
        _,current=stage(core,current,observed,received,coarse,action,variance,logvar)
    innovation=action.adjoint(observed-action(first))
    inputs=(current,(observed-base)[:,None],innovation[:,None],(prior1-base)[:,None],1.)
    return inputs,first


def fit_lora(rt, gain, rng, seed, *, smoke):
    physical,legacy,_,batch,aperture,reader,_,count,domains=cue.lora_fit_paths(
        rt,rng,smoke=smoke,unique_per_rx=STEPS['lora'],strong_seed=seed)
    physical.eval().requires_grad_(False)
    params=list(gain.parameters())
    optimizer=torch.optim.AdamW(params,lr=2e-4,weight_decay=1e-4)
    started=monotonic()
    for step in range(1,2 if smoke else STEPS['lora']+1):
        clean,observed=batch(step)
        inputs=lora_features(legacy,physical,torch.cat((observed,clean)))
        base,clean_base=inputs[0].chunk(2)
        fused,preserved=gain(*inputs).chunk(2)
        if step==1:
            torch.testing.assert_close(fused,base,rtol=0.,atol=0.)
        reference,proposal=aperture(torch.cat((clean,fused))).chunk(2)
        with torch.no_grad():
            target=reader(reference)[1]
        feature=1.-F.cosine_similarity(reader(proposal)[1],target,dim=-1,eps=1e-6).mean()
        x,y=[torch.complex(a[:,:,0],a[:,:,1]).flatten(1) for a in (reference,proposal)]
        loss=2*feature+.25*packet_error(y,x).mean()+4*packet_error(preserved,clean_base).mean()
        update(step,'lora',loss,optimizer,params,(gain,) if step==1 else ())
    if any(p.grad is not None for p in reader.parameters()):
        raise ValueError('Expected the frozen E104 feature teacher')
    frozen=sum(p.numel() for model in (physical,legacy) for p in model.parameters())
    return None,count,domains,started,frozen


def waveform_risk(result, clean, signature):
    feature=(local_nonlinear_features(result)-signature).square().mean((1,2))
    return (packet_error(result,clean)+.5*feature).mean()


def fit_wisig(rt, gain, rng, *, smoke):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader=wisig_paths(rt,uncompressed_anchor=True)
    if reader is not None:
        raise ValueError('Early MAP supervision is classifier-free on WiSig')
    steps,per_domain=(1,1) if smoke else (STEPS['wisig'],WISIG_PER_DOMAIN)
    clean,observed,groups=cue.wisig_routed_source(rt,source,allowed,rng,count=per_domain,namespace=WISIG_NAMESPACE)
    expected,=frozen_recovery(anchor,(clean,))
    order=np.stack([np.concatenate([rng.permutation(per_domain) for _ in range(steps//per_domain)])+per_domain*i
                    for i in range(groups)],axis=1)
    student=physical.r17.eval().requires_grad_(False)
    student.prior.requires_grad_(True)
    priors,gains=list(student.prior.parameters()),list(gain.parameters())
    params=[*priors,*gains]
    optimizer=torch.optim.AdamW([dict(params=priors,lr=2e-5),dict(params=gains,lr=2e-4)],weight_decay=1e-4)
    started=monotonic()
    for step in range(1,steps+1):
        rows=torch.tensor(order[step-1].tolist(),device=DEVICE,dtype=torch.long)
        x,y=clean.index_select(0,rows),observed.index_select(0,rows)
        inputs,mapped1=wisig_features(student,torch.cat((y,x)))
        fused,preserved=gain(*inputs).chunk(2)
        clean_anchor=expected.index_select(0,rows)
        if step==1:
            torch.testing.assert_close(preserved,clean_anchor,rtol=3e-4,atol=5e-6)
            torch.testing.assert_close(fused,inputs[0].chunk(2)[0],rtol=0.,atol=0.)
        early=mapped1[:len(x)]
        signature=local_nonlinear_features(x)
        loss=(waveform_risk(fused,x,signature)+2*waveform_risk(early,x,signature)
              +4*packet_error(preserved,clean_anchor).mean())
        update(step,'wisig',loss,optimizer,params,(student.prior,gain) if step==1 else ())
    return student.prior,len(clean),groups,started,sum(p.numel() for p in student.frozen.parameters())

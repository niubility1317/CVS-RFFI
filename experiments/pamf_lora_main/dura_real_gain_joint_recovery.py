"""Joint recovery with real spectral gain and DURA's physical evidence."""

from typing import NamedTuple

import torch
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_first_stage import variance_feature
from experiments.pamf_lora_main.dura_real_gain_native_conditioning import lora_coordinates
from experiments.pamf_lora_main.dura_real_gain_precision import ObservationWeightedAction
from experiments.pamf_lora_main.w24_native_dura import NativeActionEstimator, capture_scale
from experiments.pamf_r46_cuda_graph.program import StaticAction, estimate as static_wisig_action
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq,pair


def lora_outputs(legacy,sensor,gain,wave,*,static=False):
    anchor,residual,coordinate,edit=lora_coordinates(legacy,wave,return_edit=True)
    with torch.no_grad():
        scale=capture_scale(wave)
        observed=wave/scale
        received=pair(observed)
        if static:
            action,_=NativeActionEstimator.forward(sensor.estimator,received,sensor.coarse(received),
                                                   action_type=StaticAction)
        else:
            _,action,_=sensor.estimate(received)
        physical=action.adjoint(observed-action(anchor.detach()/scale))*scale
        evidence=physical.unflatten(-1,(8,1024))/coordinate
    delta=gain(residual,evidence,direction=edit)
    return anchor+(delta*coordinate).flatten(1),anchor,action


def lora_restore(legacy,sensor,gain,wave,*,use_gain=True):
    if not use_gain:
        return legacy(wave)
    return lora_outputs(legacy,sensor,gain,wave)[0]


def action_is_finite(action):
    return torch.stack([torch.isfinite(field).all() for field in (action.kernel,action.main,action.image)]).all()


class WiSigResult(NamedTuple):
    waveform: torch.Tensor
    first: torch.Tensor
    action: object
    variance: torch.Tensor


def wisig_restore(model,gain,observed,*,use_gain=True,static=False):
    """Use one learned positive spectral precision in all three MAP steps."""
    received=pair(observed)
    sensor=model.frozen
    coarse=sensor.coarse(received)
    if static:
        action,variance=static_wisig_action(sensor.estimator,received,coarse)
    else:
        action,variance=sensor.estimator(received,coarse)
    current=complex_iq(coarse)
    innovation=observed-action(current)
    if use_gain:
        physical=action.adjoint(innovation)
        change,_=gain.spectral_change(innovation[:,None],physical[:,None])
        operator=ObservationWeightedAction(action,1.+change[:,0])
    else:
        operator=action
    logvar=variance_feature(variance,observed.shape[-1])
    for index,prior in enumerate(model.prior):
        if index:
            innovation=observed-action(current)
        backprojected=operator.adjoint(innovation)
        feature=pair(backprojected)
        feature=feature/(feature.square().mean((1,2),keepdim=True)+1e-6).sqrt()
        proposal=complex_iq(coarse+SCALE*prior(torch.cat((received,coarse,pair(current),feature,logvar),dim=1)))
        current=reused_map(operator,proposal,current,variance[:,None],backprojected)
        if not index:
            first=current
    return WiSigResult(current,first,action,variance)


def source_action_loss(result,observed,reference):
    """Calibrate against source clean/received pairs without simulation traces."""
    residual=(result.action(reference)-observed).abs().square().mean(-1)
    noise=(.5*residual.detach()).clamp(1e-7,1.).log()
    noise_risk=F.smooth_l1_loss(result.variance.log(),noise)
    return .08*residual.mean()+.01*noise_risk

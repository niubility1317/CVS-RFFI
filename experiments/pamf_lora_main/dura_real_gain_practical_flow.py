"""Source-trained conditional trajectory for restoring the native Practical IQ."""

import torch
from torch import nn

from experiments.pamf_lora_main.dura_real_gain_lifted_detail import (
    CLEAN_SCALE, INPUT_CHANNELS, MAX_EDIT, LiftedRecovery, risk_detail,
)
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import rms
from experiments.pamf_restoration.models import pair, zero_output


WIDTH = 32
STEPS = 2
PRACTICAL_LIMIT = .15
QUADRATURE_WEIGHT = .5
PHASE_WEIGHT = .25


def cap_edit(edit, anchor):
    cap = PRACTICAL_LIMIT * anchor.norm(dim=-1, keepdim=True)
    return edit * (cap / edit.norm(dim=-1, keepdim=True).clamp_min(1e-12)).clamp_max(1.)


def shape_velocity(anchor, velocity):
    """Decompose each spectral edit into real gain and quadrature components."""
    base, effect = torch.fft.fft(torch.stack((anchor, velocity), dim=1), norm='ortho').unbind(1)
    gain = (base.conj()*effect).real / base.abs().square().clamp_min(1e-8)
    radial = base * gain
    return torch.fft.ifft(radial + QUADRATURE_WEIGHT*(effect-radial), norm='ortho')


def conv(in_channels, dilation=1):
    return nn.Sequential(nn.Conv1d(in_channels, WIDTH, 5, dilation=dilation, padding=2*dilation), nn.SiLU())


class VelocityField(nn.Module):
    def __init__(self):
        super().__init__()
        self.start = conv(INPUT_CHANNELS+3)
        self.down = nn.ModuleList(conv(WIDTH) for _ in range(3))
        self.body = nn.Sequential(conv(WIDTH, 2), conv(WIDTH, 4), conv(WIDTH, 8))
        self.up = nn.ModuleList(conv(2*WIDTH) for _ in range(3))
        self.out = zero_output(nn.Conv1d(WIDTH, 2, 1))

    def forward(self, context, state, time):
        t = time[:, None].expand(-1, 1, state.shape[-1])
        h = self.start(torch.cat((context,pair(state),t),dim=1))
        skip = []
        for layer in self.down:
            skip.append(h)
            h = layer(nn.functional.avg_pool1d(h,2))
        h = self.body(h)
        for earlier,layer in zip(reversed(skip),self.up,strict=True):
            h = layer(torch.cat((earlier,h.repeat_interleave(2,dim=-1)),dim=1))
        raw = self.out(h)
        return shape_velocity(state,torch.complex(raw[:,0],raw[:,1]))


def integrate(net, context, initial):
    state = initial
    for i in range(STEPS):
        time = initial.real.new_full((len(initial),1),i / STEPS)
        step = net(context,state,time) / STEPS
        state = initial + cap_edit(state+step-initial,initial)
    return state


def source_flow_loss(net, context, anchor, scale, clean, time):
    count, length = clean.shape
    native = anchor / scale
    goal = clean.expand_as(anchor)
    velocity = cap_edit((goal-anchor).flatten(0,1) / scale.flatten(0,1),native.flatten(0,1)).reshape(2,count,length)
    times = time.expand(2,-1,-1)
    state = native + times*velocity
    estimate = net(context.flatten(0,1),state.flatten(0,1),times.flatten(0,1)).reshape_as(state)
    error = (estimate-velocity).abs().square().mean(-1)
    # Recover the feasible endpoint under the same bound used in the deployment trajectory.
    endpoint = state + (1. - times) * estimate
    edit = cap_edit((endpoint-native).flatten(0,1),native.flatten(0,1)).reshape_as(state)
    recovered = anchor+scale*edit
    phase = risk_detail(recovered.flatten(0,1),goal.flatten(0,1)).unflatten(0,(2,count))
    target_amplitude = rms(clean).square().squeeze(-1)
    relative = (recovered-goal).abs().square().mean(-1)/target_amplitude
    discrepancy = (recovered[0]-recovered[1]).abs().square().mean(-1)/target_amplitude
    risk = error + .30 * relative + PHASE_WEIGHT * phase
    return .5 * (risk.mean() + risk.amax(0).mean()) + .10 * discrepancy.mean()


class PracticalFlowRecovery(LiftedRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.field = VelocityField()

    def recover(self, raw):
        features,anchor,scale,limit,local = self.cues(raw)
        clean = self.correct(features,anchor,scale,limit)
        initial = anchor / scale
        moved = integrate(self.field,features,initial)
        practical = anchor + scale*(moved-initial)
        output = torch.where(limit > CLEAN_SCALE*MAX_EDIT + 1e-7,practical,clean)
        dose = (output-anchor).norm(dim=-1,keepdim=True) / anchor.norm(dim=-1,keepdim=True).clamp_min(1e-12)
        return output,local,anchor,dose

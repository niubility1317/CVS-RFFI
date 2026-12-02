"""Estimate repeated packet structure inside a native DURA MAP solve."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import (
    CoordinateRecovery, clean_training_loss, coverage, source_phase, unit, wave_risk,
)
from experiments.pamf_lora_main.dura_real_gain_coupled_solve import Observation, power
from experiments.pamf_lora_main.dura_real_gain_spectral_likelihood import normal_delta
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import limit_norm
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


LO_REPEAT = (0, 8, 1024)
WI_REPEAT = (80, 4, 20)
WIDTHS = (16, 24, 40, 56)
STAGES = 2
LIKELIHOOD_CAP = (.18, 6.)
LORA_EDIT_LIMIT = .08
RECURRENCE_PRECISION = .40
GAIN_RANGE = .65
EVIDENCE_LIMIT = .30
REPEAT_WEIGHT = .20
PAIR_WEIGHT = .10


class RepeatFrame:
    """The orthogonal projector onto rotations of the same packet symbol."""

    def __init__(self, reference, layout):
        self.start, self.count, self.width = layout
        self.end = self.start + self.count * self.width
        self.length = reference.shape[-1]
        blocks = self.blocks(reference)
        first = blocks[:, :1]
        self.phase = unit((first.conj() * blocks).sum(-1, keepdim=True))

    def blocks(self, waveform):
        return waveform[:, self.start:self.end].unflatten(-1, (self.count, self.width))

    def align(self, waveform):
        return self.blocks(waveform) * self.phase.conj()

    def reduce(self, waveform):
        return self.align(waveform).mean(1)

    def lift(self, symbol):
        restored = (self.phase * symbol[:, None]).flatten(1)
        return F.pad(restored, (self.start, self.length - self.end))

    def project(self, waveform):
        return self.lift(self.reduce(waveform))


class RepeatedEvidence(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(5, 24, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(24, 1, 1)),
        )
        nn.init.constant_(self.network[-1].bias, -1.5)

    def forward(self, frame, base, innovation, variance):
        aligned = frame.align(innovation)
        halves = torch.stack((aligned[:, ::2].mean(1), aligned[:, 1::2].mean(1)), dim=1)
        source = frame.reduce(base)
        reference = torch.fft.fft(source, norm='ortho')
        left, right = torch.fft.fft(halves, norm='ortho').unbind(1)
        pa, pb, pc = (power(x) for x in (left, right, reference))
        scale = pc.mean(-1, keepdim=True).clamp_min(1e-8)
        denom = ((pa + .02 * scale) * (pb + .02 * scale)).sqrt()
        correlation = ((left.conj() * right).real / denom).clamp(-1., 1.)
        noise = (variance.log() / 8.).clamp(-2., .5)[:, None].expand_as(pc)
        inputs = torch.stack(((pa / scale).log1p(), (pb / scale).log1p(),
                              (pc / scale).log1p(), correlation, noise), dim=1)
        gain = GAIN_RANGE * self.network(inputs).squeeze(1).sigmoid() * correlation.clamp_min(0.)
        estimated = torch.fft.ifft(gain * (.5 * (left + right)), norm='ortho')
        return frame.lift(estimated)


class RecurrencePrior(nn.Module):
    def __init__(self, lora):
        super().__init__()
        self.groups = 8 if lora else 1
        self.layout = LO_REPEAT if lora else WI_REPEAT
        self.lora = lora
        self.stages = nn.ModuleList(Core(incoming=11, widths=WIDTHS) for _ in range(STAGES))
        self.evidence = RepeatedEvidence()

    def forward(self, obs, action, *, use_gain):
        base = obs.anchor if self.lora else obs.coarse
        frame = RepeatFrame(base, self.layout)
        base_received = action(base)
        support = coverage(action)
        mean_support = support.mean(-1, keepdim=True).clamp_min(1e-6)
        normalization = support + .15 * mean_support + obs.sigma[:, None]
        backprojection = action.adjoint(obs.received) / normalization
        first_residual = action.adjoint(obs.received - base_received) / normalization
        aligned_evidence = limit_norm(first_residual, base, EVIDENCE_LIMIT)
        repeated = (self.evidence(frame, base, aligned_evidence, obs.sigma)
                    if use_gain else torch.zeros_like(base))
        beta = RECURRENCE_PRECISION
        ratio = (SCALE**2 / obs.sigma[:, None]).clamp_max(LIKELIHOOD_CAP[0 if self.lora else 1])
        noise = (obs.sigma.log().clamp(-16., 4.) / 8.)[:, None, None].expand(-1, 1, base.shape[-1])
        measured = base_received if self.lora else obs.received
        current, prediction = base, base_received
        outputs = []
        for index, stage in enumerate(self.stages):
            residual = action.adjoint(measured - prediction)
            normalized = residual / normalization
            features = (base, backprojection, current, aligned_evidence, normalized + repeated)
            if self.lora:
                features = tuple(frame.align(x).flatten(1) for x in features)
            difference = SCALE * complex_iq(stage(torch.cat((*map(pair, features), noise), dim=1)))
            if self.lora:
                difference = frame.lift(difference.unflatten(-1, (frame.count, frame.width)).mean(1))
            recurrence_residual = frame.project(base - current) + repeated
            rhs = base + difference - current + ratio * residual + beta * recurrence_residual
            if self.lora:
                rhs = frame.project(rhs)

            def normal(delta):
                back = action.adjoint(action(delta))
                if self.lora:
                    back = frame.project(back)
                return delta + ratio * back + beta * frame.project(delta)

            current = current + normal_delta(rhs, normal)
            if self.lora:
                current = base + limit_norm(current - base, base, LORA_EDIT_LIMIT)
            outputs.append(current)
            if index + 1 < STAGES:
                prediction = action(current)
        return outputs


class RecurrenceRecovery(CoordinateRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.real_prior = RecurrencePrior(anchor == 'real_gain')


def training_loss(model, obs, clean):
    count = len(clean)
    prior = model.real_prior
    practical = Observation(*(value[:2 * count] for value in obs))
    action = Action(practical.kernel, practical.main, practical.image)
    first, final = prior(practical, action, use_gain=True)
    source = clean.repeat(2, 1) / practical.scale
    base = practical.anchor if prior.lora else practical.coarse
    plane = RepeatFrame(base, prior.layout)
    if prior.lora:
        phase = source_phase(source, base, prior.groups)
        target = (source.unflatten(-1, (prior.groups, -1)) * phase).flatten(1)
        canonical = (final.unflatten(-1, (prior.groups, -1)) * phase.conj()).flatten(1)
    else:
        target, canonical = source, final
    error = (.30 * wave_risk(first, target) + wave_risk(final, target)).unflatten(0, (2, count))
    scale = power(source).mean(-1).clamp_min(1e-8)
    repeat_error = (power(plane.reduce(final - target)).mean(-1) / scale).mean()
    left, right = (practical.scale * canonical).unflatten(0, (2, count))
    consistency = (power(left - right).mean(-1) / power(clean).mean(-1).clamp_min(1e-8)).mean()
    hard_loss = .5 * (error.mean() + error.amax(0).mean()) + REPEAT_WEIGHT * repeat_error + PAIR_WEIGHT * consistency
    return clean_training_loss(model, obs, clean), hard_loss


def practical_probe(model):
    prior = model.real_prior
    return (*(stage.out.weight for stage in prior.stages), prior.evidence.network[-1].weight)

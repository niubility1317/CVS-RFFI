"""One native recording graph for packet-domain and unfolded posterior recovery."""

from typing import NamedTuple

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_action_restore.operators import Action
from experiments.pamf_lora_main.shared_scratch_model import PacketActionEstimator
from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation
from experiments.pamf_lora_main.w24_packet_unet import PacketUNet
from experiments.pamf_r46_cuda_graph.program import StaticAction
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_reception_restore.models import ComplexTFUNet, Core
from experiments.pamf_restoration.models import complex_iq, pair, zero_output
from experiments.pamf_uncertainty_restore.models import weighted_map


RAW_PRESERVATION_PROBABILITY = .90


def rms(value):
    return value.abs().square().mean(-1, keepdim=True).clamp_min(1.e-12).sqrt()


def phase_frame(groups, reference):
    width = groups.shape[-1]
    size = 8 * width
    bins = torch.fft.fft(groups * reference.conj(), n=size).abs().argmax(-1)
    bins = (bins + size // 2) % size - size // 2
    time = torch.arange(width, device=groups.device)
    angle = 2 * torch.pi * bins[..., None] * time / size
    rotation = reference * torch.polar(torch.ones_like(angle), angle)
    framed = groups * rotation.conj()
    lag = 3 * width // 32
    slope = (framed[..., lag:] * framed[..., :-lag].conj()).mean(-1).angle() / lag
    angle = slope.clamp(-torch.pi / size, torch.pi / size)[..., None] * time
    rotation = rotation * torch.polar(torch.ones_like(angle), angle)
    framed = groups * rotation.conj()
    tone = framed.mean(-1, keepdim=True)
    quality = (tone.abs().square() / framed.abs().square().mean(-1, keepdim=True).clamp_min(1.e-8)).clamp(0, 1)
    phase = torch.where(tone.abs() > 1.e-8, tone / tone.abs().clamp_min(1.e-8), 1.)
    return rotation * phase, quality


class PacketCoarse(NamedTuple):
    waveform: torch.Tensor
    measured: torch.Tensor
    prior: torch.Tensor
    rotation: torch.Tensor
    scale: torch.Tensor
    packet_scale: torch.Tensor
    quality: torch.Tensor


class NativePacketPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.anchor = PacketUNet(across_chirps=True, center=1024, native_width=True)
        self.gain = SpectralInnovation(phase_aware=True)
        self.register_buffer('reference_phase', torch.ones(1024, dtype=torch.complex64))
        self.register_buffer('use_calibrated_frame', torch.tensor(False))
        self.register_buffer('scale_exponent', torch.zeros(()))
        self.register_buffer('power_floors', torch.tensor([1.e-12, 1.e-8]), persistent=False)

    def prepare_coarse(self, raw, *, static_band=False):
        packet_scale = rms(raw).pow(self.scale_exponent)
        normalized = raw / packet_scale
        groups = normalized.unflatten(-1, (8, -1))
        with torch.no_grad():
            rotation, tone_quality = phase_frame(groups, self.reference_phase[:groups.shape[-1]])
            rotation = torch.where(self.use_calibrated_frame, rotation, 1.)
            framed = groups * rotation.conj()
            floor = torch.where(self.use_calibrated_frame, self.power_floors[1], self.power_floors[0])
            scale = framed.abs().square().mean(-1, keepdim=True).clamp_min(floor).sqrt()
            measured = framed / scale
            coherence = (measured[..., 1:] * measured[..., :-1].conj()).mean(-1, keepdim=True).abs().clamp_max(1.)
            quality = torch.where(self.use_calibrated_frame, tone_quality, coherence)
            edges = torch.cat((groups[..., :24], groups[..., -24:]), dim=-1)
        corrected = self.anchor(measured, quality, scale, edges, static_band=static_band)[-1]
        difference = corrected - measured
        coarse = normalized + .5 * (difference * rotation * scale).flatten(-2)
        return PacketCoarse(coarse, measured, measured + .5 * difference, rotation, scale, packet_scale,
                            quality.squeeze(-1))

    def finish_coarse(self, frame, *, static_band=False, adjustment=None):
        coarse, prior = frame.waveform, frame.prior
        if adjustment is not None:
            normalized = adjustment / frame.packet_scale
            coarse = coarse + normalized
            prior = prior + normalized.reshape_as(prior) * frame.rotation.conj() / frame.scale
        update = self.gain(frame.measured, prior, static_band=static_band)
        restored = coarse + (update * frame.rotation * frame.scale).flatten(-2)
        return restored * frame.packet_scale

    def forward(self, raw, *, static_band=False, return_coarse=False):
        frame = self.prepare_coarse(raw, static_band=static_band)
        restored = self.finish_coarse(frame, static_band=static_band)
        if return_coarse:
            return restored, frame.quality, frame.waveform * frame.packet_scale
        return restored, frame.quality


class Measurement(NamedTuple):
    normalized: torch.Tensor
    action: Action
    sigma: torch.Tensor
    scale: torch.Tensor


class PosteriorCoarse(NamedTuple):
    raw: torch.Tensor
    observed: torch.Tensor
    received: torch.Tensor
    coarse: torch.Tensor
    scale: torch.Tensor


class PosteriorLastStep(NamedTuple):
    current: torch.Tensor
    proposal: torch.Tensor
    predicted: torch.Tensor
    residual: torch.Tensor
    backprojected: torch.Tensor
    measurement: Measurement
    valid: torch.Tensor


class NativePosteriorPath(nn.Module):
    def __init__(self):
        super().__init__()
        self.coarse = ComplexTFUNet()
        self.estimator = PacketActionEstimator()
        self.priors = nn.ModuleList(Core(incoming=9) for _ in range(3))
        self.register_buffer('scale_exponent', torch.zeros(()))
        self.register_buffer('variance_from_minimum', torch.tensor(False))

    def prepare_coarse(self, raw):
        scale = rms(raw).pow(self.scale_exponent)
        observed = raw / scale
        received = pair(observed)
        return PosteriorCoarse(raw, observed, received, self.coarse(received), scale)

    def measure(self, frame, *, reuse_innovation=False):
        action, sigma = self.estimator(frame.received, frame.coarse, variance_from_minimum=self.variance_from_minimum,
                                       action_factory=StaticAction if reuse_innovation else Action)
        return Measurement(frame.observed, action, sigma, frame.scale)

    def solve_prepared(self, frame, *, reuse_innovation=False, return_coarse=False, adjustment=None,
                       return_last_step=False, return_stages=False):
        if return_last_step and not reuse_innovation:
            raise ValueError('Last-step state requires the residual-reuse solver')
        if return_last_step and return_stages:
            raise ValueError('Choose the last-step state or the complete stage trace')
        raw, observed, received, coarse, scale = frame
        measurement = self.measure(frame, reuse_innovation=reuse_innovation)
        action, sigma = measurement.action, measurement.sigma
        if adjustment is not None:
            coarse = coarse + pair(adjustment / scale)
        variance = sigma[:, None].expand_as(observed.real)
        logvar = variance.log().clamp(-16, 4)[:, None] / 8
        current = complex_iq(coarse)
        checks = []
        stages = [] if return_stages else None
        if reuse_innovation:
            checked = (raw, coarse, action.kernel, action.main, action.image, sigma)
            checks.extend(torch.isfinite(value).all() for value in checked)
            checks.append((sigma > 0).all())
        for index, prior in enumerate(self.priors):
            predicted = action(current)
            difference = observed - predicted
            residual = action.adjoint(difference)
            innovation = pair(residual)
            innovation = innovation / (innovation.square().mean((1, 2), keepdim=True) + 1.e-6).sqrt()
            proposal = coarse + SCALE * prior(torch.cat((received, coarse, pair(current), innovation, logvar), 1))
            if return_last_step and index == len(self.priors) - 1:
                return PosteriorLastStep(current, complex_iq(proposal), predicted, difference, residual,
                                         measurement, torch.stack(checks).all())
            if reuse_innovation:
                current = reused_map(action, complex_iq(proposal), current, sigma[:, None], residual)
                checks.append(torch.isfinite(current).all())
            else:
                current = weighted_map(action, observed, complex_iq(proposal), variance, steps=2, initial=current)
            if return_stages:
                stages.append(scale * current)
        valid = torch.stack(checks).all() if reuse_innovation else None
        result = scale * current, measurement, valid
        if return_coarse:
            result = (*result, scale * complex_iq(coarse))
        if return_stages:
            result = (*result, tuple(stages))
        return result

    def solve(self, raw, *, reuse_innovation=False, return_coarse=False):
        return self.solve_prepared(self.prepare_coarse(raw), reuse_innovation=reuse_innovation,
                                   return_coarse=return_coarse)

    def forward(self, raw, *, return_measurement=False):
        waveform, measurement, _ = self.solve(raw)
        if return_measurement:
            return waveform, measurement.sigma, measurement
        return waveform, measurement.sigma


class Branches(NamedTuple):
    raw: torch.Tensor
    local: torch.Tensor
    posterior: torch.Tensor
    features: torch.Tensor


def route_iq(raw, local, posterior, weights, mode):
    if mode == 'winner':
        choice = weights.argmax(1)
    elif mode == 'raw_protection':
        best_restoration = 1 + weights[:, 1:].argmax(1)
        choice = torch.where(weights[:, 0] >= RAW_PRESERVATION_PROBABILITY, 0, best_restoration)
    else:
        raise ValueError('Expected a registered native routing mode')
    candidates = torch.stack((raw, local, posterior), dim=1)
    return candidates[torch.arange(len(raw), device=raw.device), choice], choice


class WaveformGate(nn.Module):
    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(12, 48), nn.SiLU(), nn.Linear(48, 32),
                                   nn.SiLU(), zero_output(nn.Linear(32, 3)))
        self.register_buffer('center', torch.zeros(12))
        self.register_buffer('spread', torch.ones(12))

    def forward(self, features):
        return self.score((features - self.center) / self.spread).softmax(1)


class UnifiedInheritedFusion(nn.Module):
    """Learn one IQ-only fusion rule over the same two parameterized branches."""

    def __init__(self):
        super().__init__()
        self.packet = NativePacketPath()
        self.physical = NativePosteriorPath()
        self.gate = WaveformGate()

    def branches(self, received, *, return_measurement=False):
        local, quality = self.packet(received)
        posterior, variance, *measurement = self.physical(received, return_measurement=return_measurement)
        result = self.branch_features(received, local, quality, posterior, variance)
        return (result, measurement[0]) if return_measurement else result

    @staticmethod
    def branch_features(received, local, quality, posterior, variance):
        scale = rms(received)
        raw = received / scale
        delta = (local - received) / scale
        innovation = (posterior - received) / scale
        correlation = tuple((raw[:, lag:] * raw[:, :-lag].conj()).mean(1).abs() for lag in (1, 4, 16))
        rms_edits = tuple(rms(edit).log1p().squeeze(1) for edit in (delta, innovation, delta-innovation))
        phase_agreement = tuple((candidate * raw.conj()).mean(1).real for candidate in (delta, innovation))
        features = torch.stack((scale.squeeze(1).log(), variance.log(), quality.mean(1), quality.amin(1),
                                *correlation, *rms_edits, *phase_agreement), dim=1)
        return Branches(received, local, posterior, features.clamp(-20, 20))

    def accelerated_branches(self, received):
        local, quality = self.packet(received, static_band=True)
        posterior, measurement, valid = self.physical.solve(received, reuse_innovation=True)
        branches = self.branch_features(received, local, quality, posterior, measurement.sigma)
        valid = valid & torch.isfinite(local).all() & torch.isfinite(posterior).all() & torch.isfinite(branches.features).all()
        return branches, valid

    def fuse(self, branches):
        weights = self.gate(branches.features)
        local = weights[:, 1, None] * (branches.local - branches.raw)
        physical = weights[:, 2, None] * (branches.posterior - branches.raw)
        return branches.raw + local + physical, weights

    def forward(self, received, *, return_parts=False, routing=None):
        paired = received.ndim == 3
        if paired:
            if received.shape[1:] != (2, 256) or received.dtype != torch.float32:
                raise ValueError('Expected native float32 WiSig I/Q [B,2,256]')
            received = complex_iq(received)
        if (received.ndim != 2 or received.shape[-1] not in (256, 8192)
                or received.dtype != torch.complex64 or not len(received)):
            raise ValueError('Expected the registered native complex64 sample grid')
        branches = self.branches(received)
        restored, weights = self.fuse(branches)
        if routing is not None:
            restored, _ = route_iq(branches.raw, branches.local, branches.posterior, weights, routing)
        outputs = (restored, branches.local, branches.posterior)
        if paired:
            outputs = tuple(pair(value) for value in outputs)
        return (*outputs, weights) if return_parts else outputs[0]

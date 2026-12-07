"""Estimate additive complex interference in DURA's observation coordinates."""

import math
from copy import deepcopy
from functools import partial

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_restoration.models import complex_iq, pair

from .data import BANDWIDTH_HZ
from .w24_native_dura import capture_scale
from .w24_native_spectral_innovation import SpectralInnovation


class ObservationResidual(nn.Module):
    """Separate a pointwise noise estimate from the action and clean-IQ priors."""

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(4, 24, 9, padding=4),
            nn.SiLU(),
            nn.Conv1d(24, 24, 9, dilation=4, padding=16),
            nn.SiLU(),
            nn.Conv1d(24, 24, 9, dilation=16, padding=64),
            nn.SiLU(),
            nn.Conv1d(24, 2, 1),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, observed, predicted_received):
        discrepancy = observed - predicted_received
        return complex_iq(self.network(torch.cat((pair(observed), pair(discrepancy)), dim=1)))


CHIRP_POINTS = 1024
NATIVE_FS = 1_000_000
OFFBAND_START = 180_000


def nominal_chirp():
    time = torch.arange(CHIRP_POINTS, dtype=torch.float64) / NATIVE_FS
    duration = CHIRP_POINTS / NATIVE_FS
    phase = 2 * torch.pi * BANDWIDTH_HZ * (time.square() / (2 * duration) - time / 2)
    return torch.exp(1j * phase).to(torch.complex64)


class ChirpObservationResidual(ObservationResidual):
    """Apply the same complex residual network in each chirp's unwound frame."""

    def __init__(self):
        super().__init__()
        self.register_buffer('chirp', nominal_chirp(), persistent=False)

    def forward(self, observed, predicted_received):
        observed, predicted = (x.reshape(-1, CHIRP_POINTS) * self.chirp.conj()
                               for x in (observed, predicted_received))
        estimate = super().forward(observed, predicted)
        return (estimate * self.chirp).reshape(-1, 8 * CHIRP_POINTS)


class SpectralObservationResidual(nn.Module):
    """Use real spectral gains on the receive innovation before DURA's solve."""
    def __init__(self):
        super().__init__()
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.spectral = SpectralInnovation(phase_aware=True)

    def forward(self, observed, predicted_received):
        signal, prediction = (x.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
                              for x in (observed, predicted_received))
        return (self.spectral(signal, prediction) * self.chirp).reshape_as(observed)


def peer_reference(chirps):
    """Align the other chirps on opposite-parity samples before making each estimate."""
    count = chirps.shape[1]
    distinct = ~torch.eye(count, dtype=torch.bool, device=chirps.device)
    reference, reliability = [], []
    for parity in (0, 1):
        witness = chirps[..., 1 - parity::2]
        cross = witness @ witness.conj().transpose(-1, -2) / witness.shape[-1]
        energy = witness.abs().square().mean(-1)
        coherence = cross.abs().square() / (energy[:, :, None] * energy[:, None, :]).clamp_min(1e-12)
        weight = coherence.clamp_max(1.).square() * distinct
        gain = cross / energy[:, None, :].clamp_min(1e-12)
        gain = gain * (2. / gain.abs().clamp_min(1e-12)).clamp_max(1.)
        support = weight.sum(-1, keepdim=True)
        unknown = chirps[..., parity::2]
        aligned = (weight * gain) @ unknown
        reference.append(aligned / support.clamp_min(1e-8))
        reliability.append((support / (count - 1)).expand_as(unknown.real))
    return tuple(torch.stack(halves, dim=-1).flatten(-2) for halves in (reference, reliability))


def local_peer_reference(chirps):
    """Align other chirps from opposite-parity samples in a local receive window."""
    count = chirps.shape[1]
    distinct = (~torch.eye(count, dtype=torch.bool, device=chirps.device))[None, :, :, None]
    reference, reliability = [], []
    for parity in (0, 1):
        witness = chirps[..., 1 - parity::2]
        length = witness.shape[-1]
        product = witness[:, :, None] * witness[:, None, :].conj()
        cross_channels = F.avg_pool1d(pair(product.reshape(-1, length)), 33, stride=1, padding=16,
                                      count_include_pad=False)
        cross = complex_iq(cross_channels).reshape_as(product)
        power = witness.abs().square().flatten(0, 1)[:, None]
        energy = F.avg_pool1d(power, 33, stride=1, padding=16, count_include_pad=False).reshape_as(witness.real)
        coherence = cross.abs().square() / (energy[:, :, None] * energy[:, None, :]).clamp_min(1e-12)
        weight = coherence.clamp_max(1.).square() * distinct
        gain = cross / energy[:, None, :].clamp_min(1e-12)
        gain = gain * (2. / gain.abs().clamp_min(1e-12)).clamp_max(1.)
        support = weight.sum(dim=2)
        unknown = chirps[..., parity::2]
        reference.append((weight * gain * unknown[:, None]).sum(dim=2) / support.clamp_min(1e-8))
        reliability.append(support / (count - 1))
    return tuple(torch.stack(halves, dim=-1).flatten(-2) for halves in (reference, reliability))


class PeerWienerObservationResidual(nn.Module):
    """Estimate the current chirp from a noisy peer spectrum and its own IQ."""
    def __init__(self):
        super().__init__()
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        far = torch.fft.fftfreq(CHIRP_POINTS).abs() >= 1 / 3
        self.register_buffer('far', far, persistent=False)
        self.calibration = nn.Sequential(
            nn.Conv1d(6, 24, 9, padding=4, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 9, padding=16, dilation=4, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 2, 1),
        )
        nn.init.zeros_(self.calibration[-1].weight)
        nn.init.zeros_(self.calibration[-1].bias)

    @staticmethod
    def smooth_power(power):
        padded = F.pad(power.flatten(0, 1)[:, None], (4, 4), mode='circular')
        return F.avg_pool1d(padded, 9, stride=1).reshape_as(power)

    def noise_power(self, spectrum):
        return (spectrum[..., self.far].abs().square().median(-1, keepdim=True).values /
                math.log(2)).clamp_min(1e-6)

    def forward(self, observed, predicted_received):
        waveform, model = (x.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
                           for x in (observed, predicted_received))
        reference, _ = peer_reference(waveform)
        current, peer, prior = (torch.fft.fft(x, norm='ortho') for x in (waveform, reference, model))
        noise = self.noise_power(current)
        peer_noise = self.noise_power(peer)
        common = (self.smooth_power(peer.abs().square()) - peer_noise).clamp_min(0)
        private = (self.smooth_power((current - peer).abs().square()) - noise - peer_noise).clamp_min(0)
        bins = current.abs().square()
        agreement = (current * peer.conj()).real / (current.abs() * peer.abs()).clamp_min(1e-6)
        evidence = (common, private, bins, prior.abs().square(), peer_noise.expand_as(bins))
        features = torch.cat((torch.stack(evidence, dim=-2).div(noise.unsqueeze(-2)).log1p(),
                              agreement.unsqueeze(-2)), dim=-2)
        adjust = self.calibration(features.flatten(0, 1)).tanh().mul(2).exp()
        common_scale, private_scale = adjust.unflatten(0, current.shape[:2]).unbind(dim=-2)
        common = common * common_scale
        peer_gain = common / (common + peer_noise)
        uncertainty = private * private_scale + peer_gain * peer_noise
        innovation = current - peer_gain * peer
        residual = noise / (noise + uncertainty) * innovation
        return (torch.fft.ifft(residual, norm='ortho') * self.chirp).reshape_as(observed)


class PeerChirpObservationResidual(ChirpObservationResidual):
    """Use the repeat estimate as evidence for complex noise, retaining the current chirp."""
    reference = staticmethod(peer_reference)


    def __init__(self):
        super().__init__()
        self.network[0] = nn.Conv1d(7, 24, 9, padding=4)

    def chirp_fields(self, waveform, innovation, reference, confidence):
        channels = [pair(x.flatten(0, 1)) for x in (waveform, innovation, reference)]
        return torch.cat((*channels, confidence.flatten(0, 1)[:, None]), dim=1)

    def estimate_chirps(self, waveform, innovation, reference, confidence):
        fields = self.chirp_fields(waveform, innovation, reference, confidence)
        return complex_iq(self.network(fields)).reshape_as(waveform)

    def forward(self, observed, predicted_received):
        waveform = observed.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
        innovation = (observed - predicted_received).unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
        reference, confidence = self.reference(waveform)
        estimate = self.estimate_chirps(waveform, innovation, reference, confidence)
        return (estimate * self.chirp).reshape_as(observed)


class LocalPhaseObservationResidual(PeerChirpObservationResidual):
    """Estimate radial and tangential noise relative to a local receiver phase."""
    def local_fields(self, waveform, innovation, reference, confidence):
        smooth = F.avg_pool1d(pair(waveform.flatten(0, 1)), 17, stride=1, padding=8, count_include_pad=False)
        carrier = complex_iq(smooth).reshape_as(waveform)
        carrier = torch.where(carrier.abs() > 1e-8, carrier, waveform)
        phase = carrier / carrier.abs().clamp_min(1e-8)
        aligned = (x * phase.conj() for x in (waveform, innovation, reference))
        return self.chirp_fields(*aligned, confidence), phase

    def estimate_chirps(self, waveform, innovation, reference, confidence):
        fields, phase = self.local_fields(waveform, innovation, reference, confidence)
        return complex_iq(self.network(fields)).reshape_as(waveform) * phase


class SlowPhaseObservationResidual(LocalPhaseObservationResidual):
    """Correct slow phase without replacing the observed native magnitude."""
    def __init__(self):
        super().__init__()
        self.network[-1] = nn.Conv1d(24, 1, 1)
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def correction_angle(self, waveform, reference, amount):
        return .5 * torch.pi * amount

    def estimate_angle(self, waveform, innovation, reference, confidence):
        fields, _ = self.local_fields(waveform, innovation, reference, confidence)
        # 23 native samples cover roughly nine points in the resampled W24 center.
        smoothed = F.avg_pool1d(self.network(fields), 23, stride=1, padding=11, count_include_pad=False)
        return self.correction_angle(waveform, reference, smoothed.tanh().reshape_as(waveform.real))

    def estimate_chirps(self, waveform, innovation, reference, confidence):
        angle = self.estimate_angle(waveform, innovation, reference, confidence)
        return waveform * (1 - torch.polar(torch.ones_like(angle), angle))


class PeerSlowPhaseObservationResidual(SlowPhaseObservationResidual):
    """Estimate the fraction of the other chirps' slow phase evidence to use."""
    def correction_angle(self, waveform, reference, amount):
        local, peer = (complex_iq(F.avg_pool1d(pair(x.flatten(0, 1)), 23, stride=1, padding=11,
                                              count_include_pad=False)).reshape_as(x)
                       for x in (waveform, reference))
        discrepancy = torch.angle(peer * local.conj()).clamp(-.5 * torch.pi, .5 * torch.pi)
        return amount * discrepancy


class LocalPeerSlowPhaseObservationResidual(PeerSlowPhaseObservationResidual):
    reference = staticmethod(local_peer_reference)


class WienerSlowPhaseRefinement(nn.Module):
    """Refine phase while retaining the frozen Wiener's native magnitude."""
    def __init__(self, wiener):
        super().__init__()
        self.wiener = wiener.eval().requires_grad_(False)
        self.refinement = nn.ModuleDict({
            'phase': SlowPhaseObservationResidual(),
            'noise': nn.Sequential(nn.Linear(3, 16), nn.SiLU(), nn.Linear(16, 1)),
        })
        nn.init.zeros_(self.refinement['noise'][-1].weight)
        nn.init.zeros_(self.refinement['noise'][-1].bias)

    def residual_and_baseline(self, observed, predicted_received):
        with torch.no_grad():
            noise = self.wiener(observed, predicted_received)
        baseline = observed - noise
        evidence = torch.stack([offband_power(x) for x in (observed, baseline, noise)], dim=-1)
        log_power = evidence.clamp_min(1e-6).log()
        log_variance = (log_power[:, :1] - math.log(math.log(2))
                        + 2 * self.refinement['noise'](log_power).tanh())
        variance = log_variance.exp()
        strength = variance / (variance + .006)
        phase = self.refinement['phase']
        waveform, innovation = (x.unflatten(-1, (8, CHIRP_POINTS)) * phase.chirp.conj()
                                for x in (baseline, baseline - observed))
        reference, confidence = phase.reference(waveform)
        angle = phase.estimate_angle(waveform, innovation, reference, confidence).flatten(-2) * strength
        rotation_residual = baseline * (1 - torch.polar(torch.ones_like(angle), angle))
        return noise + rotation_residual, baseline, log_variance.squeeze(-1)

    def forward(self, observed, predicted_received):
        residual, _, _ = self.residual_and_baseline(observed, predicted_received)
        return residual


class WienerComplexRefinement(nn.Module):
    """Refine the frozen observation estimate in a local complex carrier frame."""
    def __init__(self, parent):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.refinement = nn.Sequential(
            nn.Conv1d(13, 32, 7, padding=3), nn.SiLU(),
            nn.Conv1d(32, 32, 7, dilation=4, padding=12), nn.SiLU(),
            nn.Conv1d(32, 32, 7, dilation=16, padding=48), nn.SiLU(),
            nn.Conv1d(32, 32, 7, dilation=64, padding=192), nn.SiLU(),
            nn.Conv1d(32, 3, 1),
        )
        nn.init.zeros_(self.refinement[-1].weight)
        nn.init.zeros_(self.refinement[-1].bias)

    @staticmethod
    def smooth(waveform, size):
        smooth_iq = F.avg_pool1d(pair(waveform.flatten(0, 1)), size, stride=1,
                                 padding=size // 2, count_include_pad=False)
        return complex_iq(smooth_iq).reshape_as(waveform)

    @torch.no_grad()
    def parent_terms(self, observed, predicted_received):
        removed, _, log_variance = self.parent.residual_and_baseline(observed, predicted_received)
        return removed, log_variance

    def context_features(self, baseline, frame):
        return ()

    def edit_parameters(self, features):
        return self.refinement(features)

    def refinement_context(self, observed, predicted_received, removed, log_variance):
        sense, noise, error = (x.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
                               for x in (observed, removed, observed - predicted_received))
        baseline = sense - noise
        carrier = self.smooth(baseline, 23)
        carrier = torch.where(carrier.abs() > 1e-6, carrier, baseline)
        frame = carrier / carrier.abs().clamp_min(1e-6)
        sigma = (.5 * log_variance).exp()[:, None, None]
        fields = (sense, baseline, noise, error, self.smooth(noise, 9), self.smooth(noise, 65))
        iq = [pair((field * frame.conj()).flatten(0, 1)) for field in fields]
        level = log_variance[:, None, None, None].expand(-1, 8, 1, CHIRP_POINTS).flatten(0, 1) / 8
        context = self.context_features(baseline, frame)
        return torch.cat((*iq, level, *context), dim=1), frame, noise, sigma

    def synthesize_edit(self, parameters, frame, noise, sigma):
        radial, tangent, return_noise = (x.reshape_as(frame.real) for x in parameters.tanh().unbind(1))
        local_edit = .5 * sigma * frame * self.smooth(torch.complex(radial, tangent), 9)
        edit = local_edit + .5 * return_noise * noise
        return -(edit * self.chirp).flatten(-2)

    def removed_delta(self, observed, predicted_received, removed, log_variance):
        fields, *context = self.refinement_context(observed, predicted_received, removed, log_variance)
        return self.synthesize_edit(self.edit_parameters(fields), *context)

    def residual_and_baseline(self, observed, predicted_received):
        removed, log_variance = self.parent_terms(observed, predicted_received)
        return (removed + self.removed_delta(observed, predicted_received, removed, log_variance),
                observed - removed, log_variance)

    def forward(self, observed, predicted_received):
        removed, _, _ = self.residual_and_baseline(observed, predicted_received)
        return removed


class WienerShapeRefinement(WienerComplexRefinement):
    """Preserve each parent chirp's complex gain while correcting its shape."""
    def removed_delta(self, observed, predicted_received, removed, log_variance):
        delta = super().removed_delta(observed, predicted_received, removed, log_variance)
        return chirp_shape(delta, observed - removed)


class WienerPeerShapeRefinement(WienerShapeRefinement):
    """Use aligned, cross-fitted peer chirps as evidence for the feasible edit."""
    def __init__(self, parent):
        super().__init__(parent)
        local = self.refinement[0]
        with_peers = nn.Conv1d(19, 32, 7, padding=3)
        with torch.no_grad():
            with_peers.weight.zero_()
            with_peers.weight[:, :local.in_channels].copy_(local.weight)
            with_peers.bias.copy_(local.bias)
        self.refinement[0] = with_peers

    def context_features(self, baseline, frame):
        aligned = []
        for reference in (peer_reference, local_peer_reference):
            peer, confidence = reference(baseline)
            difference = (peer - baseline) * frame.conj()
            aligned.append(pair(difference.flatten(0, 1)))
            aligned.append(confidence.flatten(0, 1)[:, None])
        return tuple(aligned)


class WienerDirectionCalibratedRefinement(WienerPeerShapeRefinement):
    """Estimate a feasible direction and calibrate its positive gain per chirp."""
    def __init__(self, backbone):
        super().__init__(backbone.parent)
        self.refinement.load_state_dict(backbone.refinement.state_dict())
        gain = nn.Sequential(nn.Linear(8, 16), nn.SiLU(), nn.Linear(16, 1))
        nn.init.zeros_(gain[-1].weight)
        nn.init.zeros_(gain[-1].bias)
        self.refinement = nn.ModuleDict({'direction': self.refinement, 'gain': gain})

    def edit_parameters(self, features):
        return self.refinement['direction'](features)

    def direction_and_gain(self, observed, predicted_received, removed, log_variance):
        delta = super().removed_delta(observed, predicted_received, removed, log_variance)
        with torch.no_grad():
            signals = (observed, observed - removed, removed, observed - predicted_received, delta)
            observed_chirps, parent, noise, error, direction = (
                x.unflatten(-1, (8, CHIRP_POINTS)) for x in signals
            )
            chirps = (observed_chirps, parent, noise, error, direction)
            power = [x.abs().square().mean(-1).clamp_min(1e-12) for x in chirps]
            agreement = [(signal.conj() * direction).real.mean(-1) / (power[i] * power[-1]).sqrt()
                         for signal, i in ((noise, 2), (error, 3))]
            features = torch.stack([*(.5 * x.log() for x in power),
                                    log_variance[:, None].expand_as(power[0]), *agreement], dim=-1)
        return delta, 2 * self.refinement['gain'](features).sigmoid()

    def removed_delta(self, observed, predicted_received, removed, log_variance):
        direction, gain = self.direction_and_gain(observed, predicted_received, removed, log_variance)
        return (direction.unflatten(-1, (8, CHIRP_POINTS)) * gain).flatten(-2)


def chirp_common_axis(reference):
    """Estimate the packet's coherent chirp axis from the frozen receive estimate."""
    chirps = reference.unflatten(-1, (8, CHIRP_POINTS))
    index = chirps.abs().square().sum(-1).argmax(-1, keepdim=True)
    anchor = chirps.gather(1, index[..., None].expand(-1, 1, CHIRP_POINTS))
    gains = (chirps * anchor.conj()).sum(-1, keepdim=True)
    return gains / torch.linalg.vector_norm(gains, dim=-2, keepdim=True).clamp_min(1e-12)


def coherent_chirp_edit(edit, reference, axis):
    chirps = edit.unflatten(-1, (8, CHIRP_POINTS))
    profile = (axis.conj() * chirps).sum(-2, keepdim=True)
    return chirp_shape((axis * profile).flatten(-2), reference)


@torch.no_grad()
def private_chirp_geometry(reference):
    """Build the small joint projector for common shape and complex chirp gains."""
    axis = chirp_common_axis(reference)
    chirps = reference.unflatten(-1, (8, CHIRP_POINTS))
    unit = chirps / torch.linalg.vector_norm(chirps, dim=-1, keepdim=True).clamp_min(1e-12)
    exclude_common = torch.eye(8, device=axis.device, dtype=axis.dtype) - axis @ axis.mH
    gram = exclude_common * (unit.conj() @ unit.transpose(-1, -2))
    inverse = torch.linalg.pinv(gram, hermitian=True, rtol=1e-5)
    return unit, axis, inverse


def private_chirp_edit(edit, unit, axis, inverse):
    chirps = edit.unflatten(-1, (8, CHIRP_POINTS))
    independent = chirps - axis * (axis.conj() * chirps).sum(-2, keepdim=True)
    coefficient = inverse @ (unit.conj() * independent).sum(-1, keepdim=True)
    gain_edit = unit * coefficient
    projected = independent - gain_edit + axis * (axis.conj() * gain_edit).sum(-2, keepdim=True)
    return projected.flatten(-2)


class WienerPrivateResponseRefinement(WienerPeerShapeRefinement):
    """Adjust only the private part of observed innovations around the frozen parent."""
    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        fields, _, noise, sigma = self.refinement_context(observed, predicted_received, removed, log_variance)
        gain = self.refinement(fields).tanh()
        gain = F.avg_pool1d(gain, 9, stride=1, padding=4, count_include_pad=False).unflatten(0, (-1, 8))
        reference = observed - removed
        innovation = (observed - predicted_received).unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
        baseline = reference.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj()
        bases = (noise, innovation - self.smooth(innovation, 9), baseline - self.smooth(baseline, 23))
        bounded = tuple(x * (2 * sigma / x.abs().clamp_min(1e-12)).clamp_max(1.) for x in bases)
        delta = .5 * (gain * torch.stack(bounded, dim=2)).sum(2)
        geometry = private_chirp_geometry(reference) if geometry is None else geometry
        return private_chirp_edit((delta * self.chirp).flatten(-2), *geometry)


class WienerJointShapeRefinement(WienerPeerShapeRefinement):
    """Decode complementary edits from a shared view of the received packet."""
    def __init__(self, parent):
        super().__init__(parent)
        self.refinement[-1] = nn.Conv1d(self.refinement[-1].in_channels, 6, 1)
        nn.init.zeros_(self.refinement[-1].weight)
        nn.init.zeros_(self.refinement[-1].bias)

    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        fields, *context = self.refinement_context(observed, predicted_received, removed, log_variance)
        reference = observed - removed
        geometry = private_chirp_geometry(reference) if geometry is None else geometry
        complement, private = (self.synthesize_edit(part, *context) for part in self.refinement(fields).chunk(2, dim=1))
        feasible = chirp_shape(complement, reference)
        return feasible + private_chirp_edit(private - feasible, *geometry)


def waveform_rms(waveform):
    return waveform.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()


def mixed_shape_direction(private, complement, fraction):
    mixed = private * fraction.sqrt() + complement * (1 - fraction).sqrt()
    return mixed / waveform_rms(mixed)


def carrier_band_masks(reference_spectrum):
    center = reference_spectrum.abs().argmax(-1, keepdim=True)
    distance = (torch.arange(CHIRP_POINTS, device=center.device) - center).abs()
    hz = torch.minimum(distance, CHIRP_POINTS - distance) * (NATIVE_FS / CHIRP_POINTS)
    return hz <= 8_000, (hz > 8_000) & (hz <= 32_000), hz > 32_000


def carrier_band_coordinates(edit, baseline, chirp):
    spectrum, reference = (torch.fft.fft(x.unflatten(-1, (8, CHIRP_POINTS)) * chirp.conj(), norm='ortho')
                           for x in (edit, baseline))
    return spectrum, carrier_band_masks(reference)


def gain_free_band(spectrum, baseline, chirp):
    native = (torch.fft.ifft(spectrum, norm='ortho') * chirp).flatten(-2)
    return chirp_shape(native, baseline)


def split_local_quadrature(edit, baseline):
    """Split an edit along and across the local observed complex phase."""
    level = baseline.abs()
    axis = torch.where(level > 0, baseline / level.clamp_min(torch.finfo(level.dtype).tiny), 1.)
    coordinates = edit * axis.conj()
    return coordinates.real * axis, 1j * coordinates.imag * axis


def middle_phase_edit(edit, baseline, chirp):
    spectrum, (_, middle, _) = carrier_band_coordinates(edit, baseline, chirp)
    return split_local_quadrature(gain_free_band(spectrum * middle, baseline, chirp), baseline)[1]


def _gain_free_masked_band(spectrum, reference, mask, chirp):
    spectrum, reference = spectrum * mask, reference * mask
    gain = (spectrum * reference.conj()).sum(-1, keepdim=True)
    gain = gain / reference.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
    spectrum = spectrum - gain * reference
    return (torch.fft.ifft(spectrum, norm='ortho') * chirp).flatten(-2)


def protected_outer_edit(edit, baseline, chirp, *, near_only=False):
    """Keep excluded coefficients and the per-chirp complex gain of the baseline."""
    spectrum, reference = (torch.fft.fft(x.unflatten(-1, (8, CHIRP_POINTS)) * chirp.conj(), norm='ortho')
                           for x in (edit, baseline))
    near, middle, _ = carrier_band_masks(reference)
    return _gain_free_masked_band(spectrum, reference, near if near_only else ~middle, chirp)


def protected_outer_split(edit, baseline, chirp):
    """Split a gain-free outer edit, retaining the correction whose gain cancels across bands."""
    spectrum, reference = (torch.fft.fft(x.unflatten(-1, (8, CHIRP_POINTS)) * chirp.conj(), norm='ortho')
                           for x in (edit, baseline))
    near, _, far = carrier_band_masks(reference)
    low, high = (_gain_free_masked_band(spectrum, reference, mask, chirp) for mask in (near, far))
    return low, high, edit - (low + high)


def protected_outer_phase(edit, baseline, chirp, *, near_only=False):
    _, phase = split_local_quadrature(edit, baseline)
    return protected_outer_edit(phase, baseline, chirp, near_only=near_only)


class CarrierSpectralPrior(nn.Module):
    """Predict each aligned signal coefficient from other chirps and adjacent bins."""

    offsets = (-8, -4, -2, -1, 1, 2, 4, 8)
    variance_floor = .05

    def __init__(self):
        super().__init__()
        self.context = nn.Sequential(
            nn.Conv1d(2 * (len(self.offsets) + 1) + 1, 32, 1), nn.SiLU(),
            nn.Conv1d(32, 32, 1), nn.SiLU(), nn.Conv1d(32, 3, 1),
        )
        nn.init.zeros_(self.context[-1].weight)
        nn.init.zeros_(self.context[-1].bias)
        self.blend = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def project_blend(self):
        self.blend.clamp_(0, 1)

    @torch.no_grad()
    def use_fixed_blend(self):
        self.blend.fill_(.5).requires_grad_(False)

    def forward(self, observed):
        peers = observed.shape[-2] - 1
        mean = (observed.sum(-2, keepdim=True) - observed) / peers
        power = observed.abs().square()
        spread = ((power.sum(-2, keepdim=True) - power) / peers - mean.abs().square()).clamp_min(0)
        evidence = torch.stack((mean, *(observed.roll(lag, dims=-1) for lag in self.offsets)), dim=-2)
        context = torch.cat((evidence.real.asinh(), evidence.imag.asinh(),
                             spread.log1p().unsqueeze(-2)), dim=-2)
        real, imag, log_variance = self.context(context.flatten(0, 1)).unflatten(
            0, observed.shape[:2],
        ).unbind(-2)
        adjustment = 2 * torch.complex(real.tanh(), imag.tanh())
        variance = self.variance_floor + (4 * (log_variance / 4).tanh()).exp()
        return mean + adjustment, variance


class WienerCarrierPriorRefinement(nn.Module):
    """Combine a carrier-aligned context prior with the current noisy coefficient."""

    def __init__(self, parent):
        super().__init__()
        self.parent = parent.eval().requires_grad_(False)
        self.register_buffer('chirp', nominal_chirp(), persistent=False)
        self.refinement = CarrierSpectralPrior()

    @torch.no_grad()
    def parent_terms(self, observed, predicted_received):
        removed, _, log_variance = self.parent.residual_and_baseline(observed, predicted_received)
        return removed, log_variance

    def spectrum(self, waveform):
        return torch.fft.fft(waveform.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj(), norm='ortho')

    def correction(self, observed, removed, log_variance):
        baseline = observed - removed
        reference = self.spectrum(baseline)
        center = reference.abs().argmax(-1, keepdim=True)
        peak = reference.gather(-1, center)
        frame = torch.where(peak.abs() > 1e-8, peak / peak.abs().clamp_min(1e-8), 1.)
        sigma = (.5 * log_variance).exp().clamp_min(1e-5)[:, None, None]
        factor = frame * sigma
        bins = torch.arange(CHIRP_POINTS, device=observed.device)
        order = (bins + center) % CHIRP_POINTS
        measured = self.spectrum(observed).gather(-1, order) / factor
        prior, variance = self.refinement(measured)
        posterior = measured + (prior - measured) / (1 + variance)
        difference = (reference.gather(-1, order) - posterior * factor) * (bins != 0)
        native = (torch.fft.ifft(difference.gather(-1, (bins - center) % CHIRP_POINTS), norm='ortho')
                  * self.chirp).flatten(-2)
        edit = chirp_shape(native, baseline) * self.refinement.blend.clamp(0, 1)
        return edit, prior, variance, order, factor

    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        return self.correction(observed, removed, log_variance)[0]

    def forward(self, observed, predicted_received):
        removed, variance = self.parent_terms(observed, predicted_received)
        return removed + self.removed_delta(observed, predicted_received, removed, variance)


class WienerBalancedDirectionRefinement(WienerJointShapeRefinement):
    """Learn the two directions separately and couple their observed packet doses."""
    def __init__(self, backbone):
        super().__init__(backbone.parent)
        calibrated = isinstance(backbone, WienerBalancedDirectionRefinement)
        if not calibrated:
            self.refinement.load_state_dict(backbone.refinement.state_dict())
        calibration = nn.Sequential(nn.Linear(8, 24), nn.SiLU(), nn.Linear(24, 2))
        nn.init.zeros_(calibration[-1].weight)
        nn.init.zeros_(calibration[-1].bias)
        self.refinement = nn.ModuleDict({'shape': self.refinement, 'calibration': calibration})
        if calibrated:
            for key, module in self.refinement.items():
                module.load_state_dict(backbone.refinement[key].state_dict())
            with torch.no_grad():
                calibration[-1].weight[0].zero_()
                calibration[-1].bias[0].zero_()

    def raw_shape_edits(self, observed, predicted_received, removed, log_variance, geometry):
        fields, *context = self.refinement_context(observed, predicted_received, removed, log_variance)
        proposed = self.refinement['shape'](fields).chunk(2, dim=1)
        return tuple(self.synthesize_edit(part, *context) for part in proposed)

    def directions_and_dose(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        reference = observed - removed
        geometry = private_chirp_geometry(reference) if geometry is None else geometry
        common_edit, private_edit = self.raw_shape_edits(observed, predicted_received, removed, log_variance, geometry)
        common_edit = chirp_shape(common_edit, reference)
        private_edit = private_chirp_edit(private_edit, *geometry)
        complement_edit = common_edit - private_chirp_edit(common_edit, *geometry)
        private_scale = waveform_rms(private_edit)
        complement_scale = waveform_rms(complement_edit)
        private = private_edit / private_scale
        complement = complement_edit / complement_scale
        with torch.no_grad():
            noise_scale = waveform_rms(removed)
            innovation_scale = waveform_rms(observed - predicted_received)
            agreement = [(branch.conj() * removed).real.mean(-1, keepdim=True) / noise_scale
                         for branch in (private, complement)]
            features = torch.cat((waveform_rms(observed).log(), noise_scale.log(), innovation_scale.log(),
                                  log_variance[:, None], private_scale.log(), complement_scale.log(), *agreement), dim=-1)
        calibration = self.refinement['calibration'](features)
        gain, ratio = calibration[..., :-1], calibration[..., -1:]
        return private, complement, .001 + .998 * ratio.sigmoid(), gain, noise_scale

    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        private, complement, fraction, gain, level = self.directions_and_dose(
            observed, predicted_received, removed, log_variance, geometry=geometry,
        )
        return mixed_shape_direction(private, complement, fraction) * gain.clamp(0, 2) * level


class WienerSpectralDirectionRefinement(WienerBalancedDirectionRefinement):
    """Add a complex direction estimated over the full dechirped chirp spectrum."""
    def __init__(self, backbone):
        super().__init__(backbone)
        spectral = nn.Sequential(
            nn.Conv1d(14, 24, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 7, dilation=4, padding=12, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 24, 7, dilation=16, padding=48, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(24, 4, 1),
        )
        nn.init.zeros_(spectral[-1].weight)
        nn.init.zeros_(spectral[-1].bias)
        if isinstance(backbone, WienerSpectralDirectionRefinement):
            spectral.load_state_dict(backbone.refinement['spectral'].state_dict())
        self.refinement['spectral'] = spectral

    def raw_shape_edits(self, observed, predicted_received, removed, log_variance, geometry):
        base = super().raw_shape_edits(observed, predicted_received, removed, log_variance, geometry)
        waveforms = (observed, observed - removed, removed, observed - predicted_received)
        sense, reference, noise, innovation = (
            torch.fft.fft(x.unflatten(-1, (8, CHIRP_POINTS)) * self.chirp.conj(), norm='ortho') for x in waveforms
        )
        axis = geometry[1]
        shared = axis * (axis.conj() * reference).sum(-2, keepdim=True)
        private = reference - shared
        anchor = shared + .25 * reference
        frame = anchor / anchor.abs().clamp_min(1e-8)
        frame = torch.where(anchor.abs() > 1e-8, frame, 1.)
        sigma = (.5 * log_variance).exp().clamp_min(1e-6)[:, None, None]
        signals = (sense, reference, noise, innovation, shared, private)
        iq = [pair((x * frame.conj() / sigma).flatten(0, 1)).asinh() for x in signals]
        reliability = (shared.abs() / (reference.abs() + sigma)).clamp_max(2.)
        level = log_variance[:, None, None].expand_as(reference.real) / 8
        context = torch.stack((reliability, level), dim=-2).flatten(0, 1)
        update = self.refinement['spectral'](torch.cat((*iq, context), dim=1)).tanh()
        updates = (complex_iq(x).reshape_as(reference) * frame * sigma * .5 for x in update.chunk(2, dim=1))
        additions = ((torch.fft.ifft(x, norm='ortho') * self.chirp).flatten(-2) for x in updates)
        return tuple(old + new for old, new in zip(base, additions, strict=True))


class WienerPhaseDirectionRefinement(WienerSpectralDirectionRefinement):
    """Apply only the local phase component of the learned edit."""

    def __init__(self, backbone, *, full_band=False):
        super().__init__(backbone)
        self.full_band = full_band

    def project_phase(self, edit, baseline):
        if self.full_band:
            return split_local_quadrature(edit, baseline)[1]
        return middle_phase_edit(edit, baseline, self.chirp)

    def phase_terms(self, observed, predicted, removed, variance, *, geometry=None):
        private, complement, fraction, gain, level = self.directions_and_dose(
            observed, predicted, removed, variance, geometry=geometry,
        )
        joint = mixed_shape_direction(private, complement, fraction)
        phase = self.project_phase(joint, observed - removed)
        return phase / waveform_rms(phase), gain, level

    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        direction, gain, level = self.phase_terms(
            observed, predicted_received, removed, log_variance, geometry=geometry,
        )
        return direction * gain.clamp(0, 2) * level


class WienerOuterPhaseRefinement(WienerPhaseDirectionRefinement):
    """Add a protected out-of-band correction after the frozen middle stage."""

    def __init__(self, middle_stage):
        super().__init__(middle_stage)
        self.parent = middle_stage.eval().requires_grad_(False)

    def project_phase(self, edit, baseline):
        return protected_outer_phase(edit, baseline, self.chirp)


class WienerNearPhaseRefinement(WienerOuterPhaseRefinement):
    """Correct only carrier-relative phase within 8 kHz of each chirp peak."""

    def project_phase(self, edit, baseline):
        return protected_outer_phase(edit, baseline, self.chirp, near_only=True)


class WienerSplitOuterPhaseRefinement(WienerOuterPhaseRefinement):
    """Calibrate near, far and cross-band directions independently."""

    def __init__(self, middle_stage):
        super().__init__(middle_stage)
        calibration = self.refinement['calibration']
        inherited = calibration[-1]
        separate = nn.Linear(inherited.in_features, 4)
        with torch.no_grad():
            separate.weight.zero_()
            separate.bias.zero_()
            separate.weight[-1].copy_(inherited.weight[-1])
            separate.bias[-1].copy_(inherited.bias[-1])
        calibration[-1] = separate

    def split_phase_terms(self, observed, predicted, removed, variance, *, geometry=None):
        direction, gains, level = self.phase_terms(observed, predicted, removed, variance, geometry=geometry)
        parts = protected_outer_split(direction, observed - removed, self.chirp)
        return tuple(part / waveform_rms(part) for part in parts), gains, level

    def removed_delta(self, observed, predicted_received, removed, log_variance, *, geometry=None):
        directions, gains, level = self.split_phase_terms(
            observed, predicted_received, removed, log_variance, geometry=geometry,
        )
        return torch.stack(directions, dim=-2).mul(gains.clamp(0, 2).unsqueeze(-1)).sum(-2) * level


class WienerFactorizedShapeRefinement(WienerPeerShapeRefinement):
    """Use separately supervised coherent and per-chirp correction branches."""
    def __init__(self, backbone):
        super().__init__(backbone.parent)
        self.refinement.load_state_dict(backbone.refinement.state_dict())
        self.refinement = nn.ModuleDict({'common': self.refinement, 'private': deepcopy(self.refinement)})

    def proposals(self, observed, predicted_received, removed, log_variance):
        fields, *context = self.refinement_context(observed, predicted_received, removed, log_variance)
        reference = observed - removed
        axis = chirp_common_axis(reference)
        common, private = (chirp_shape(self.synthesize_edit(branch(fields), *context), reference)
                           for branch in self.refinement.values())
        return common, private, reference, axis

    def removed_delta(self, observed, predicted_received, removed, log_variance):
        common, private, reference, axis = self.proposals(observed, predicted_received, removed, log_variance)
        return private + coherent_chirp_edit(common - private, reference, axis)


class SplitObservationResidual(nn.Module):
    """Use an amplitude estimate and a separate phase estimate for the same observation."""
    def __init__(self, amplitude_head, phase_head):
        super().__init__()
        self.amplitude_head = amplitude_head
        self.phase_head = phase_head

    def forward(self, observed, predicted_received):
        amplitude = (observed - self.amplitude_head(observed, predicted_received)).abs()
        phase = observed - self.phase_head(observed, predicted_received)
        return observed - amplitude * (phase / phase.abs().clamp_min(1e-12))


def offband_power(normalized):
    """Robust packet noise cue from outside the nominal 125 kHz chirp band."""
    frequency = torch.fft.fftfreq(normalized.shape[-1], d=1 / NATIVE_FS, device=normalized.device)
    spectrum = torch.fft.fft(normalized, norm='ortho')
    return spectrum[:, frequency.abs() >= OFFBAND_START].abs().square().median(dim=-1).values


def keep_low_noise(raw, candidate, active):
    return torch.where(active[:, None], candidate, raw)


def chirp_shape(delta, reference):
    reference = reference.unflatten(-1, (-1, CHIRP_POINTS))
    delta = delta.reshape_as(reference)
    gain = (reference.conj() * delta).sum(-1, keepdim=True)
    gain = gain / reference.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)
    return (delta - reference * gain).flatten(-2)


def anchor_projection(measured, removed_noise, proposal):
    """Keep each chirp's complex gain and bound the remaining DURA edit."""
    removed = removed_noise.unflatten(-1, (-1, CHIRP_POINTS))
    transverse = chirp_shape(proposal - measured, measured).reshape_as(removed)
    radius = .25 * torch.linalg.vector_norm(removed, dim=-1, keepdim=True)
    norm = torch.linalg.vector_norm(transverse, dim=-1, keepdim=True)
    return measured + (transverse * (radius / norm.clamp_min(1e-12)).clamp_max(1.)).flatten(-2)


def phase_preserving_projection(measured, removed_noise, proposal):
    """Keep the bounded solver edit on the measured complex ray at each sample."""
    bounded = anchor_projection(measured, removed_noise, proposal) - measured
    amplitude = measured.abs()
    divisor = amplitude.clamp_min(1e-12)
    direction = measured / divisor
    radial = (bounded * direction.conj()).real.maximum(-.5 * amplitude)
    return measured * (1 + radial / divisor)


def anchored_unroll(dura, received, coarse, action, variance, measurement, removed_noise, *,
                    projection=anchor_projection):
    project = partial(projection, measurement, removed_noise)
    return complex_iq(dura.unroll(received, coarse, action, variance, measurement=measurement, project=project))


def observation_context(dura, raw):
    scale = capture_scale(raw)
    observed = raw / scale
    received = pair(observed)
    coarse, action, variance = dura.estimate(received)
    predicted_received = action(complex_iq(coarse))
    return scale, observed, received, coarse, action, variance, predicted_received


def restore_with_residual(dura, residual, raw):
    scale, observed, received, coarse, action, variance, predicted = observation_context(dura, raw)
    measured = observed - residual(observed, predicted)
    output = dura.unroll(received, coarse, action, variance, measurement=measured)
    return complex_iq(output) * scale

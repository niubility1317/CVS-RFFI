"""Equal-dose carrier-band correction conditioned on observable phase references."""

import torch

from .factorized_iq_restore import ConvStack, carrier_frame, power, spectrum, unframe
from .source_pair_consistency_model import ConsistentRestorer, one_loss
from .supported_iq_model import CONTEXT, TAIL, SupportedRestorer


BASE_ARMS = ("local_carrier_phase", "peer_carrier_complex")
COMPLEMENT_ARMS = ("local_carrier_complex", "peer_carrier_phase")
POLAR_ARMS = ("local_carrier_radial", "local_carrier_polar")
ARMS = BASE_ARMS + COMPLEMENT_ARMS + POLAR_ARMS


def top_band(z):
    keep = z.abs().square().topk(z.shape[-1] // 4, dim=-1).indices
    return torch.zeros_like(z.real, dtype=torch.bool).scatter(-1, keep, True)


def recenter(z, center):
    shifts = (torch.arange(z.shape[-1], device=z.device) + center).remainder(z.shape[-1])
    return z.gather(-1, shifts)


class CarrierMeasurement(SupportedRestorer):
    def __init__(self, delay, arm):
        super().__init__("masked_inverse", delay)
        self.band_arm = arm
        self.use_peers = arm.startswith("peer_")
        self.phase_only = arm.endswith("_phase")
        self.band = ConvStack(12 if self.use_peers else 9, 1 if self.phase_only or arm == "local_carrier_radial" else 2,
                              (1, 3, 12), spectral=True)

    def refine_measurement(self, observed, noise, rotation, *, component=None):
        y = spectrum(observed, rotation)
        n = spectrum(noise, rotation)
        center = y.abs().argmax(-1, keepdim=True)
        peak = y.gather(-1, center)
        phase = torch.polar(torch.ones_like(peak.real), peak.angle())
        level = peak.abs().clamp_min(.1)
        noise_level = power(n).clamp_min(1e-8).sqrt()
        aligned = recenter(y, center) * phase.conj() / level
        estimate = recenter(n, center) * phase.conj() / noise_level
        local_strength = aligned.abs().square()
        relative_level = recenter(y - n, center) * phase.conj() / level
        support = top_band(aligned)
        concentration = local_strength.topk(16, dim=-1).values.sum(-1, keepdim=True)
        concentration = concentration / local_strength.sum(-1, keepdim=True).clamp_min(1e-8)
        f = [aligned.real, aligned.imag, estimate.real, estimate.imag,
             relative_level.real, relative_level.imag, local_strength.log1p(), support.to(n.real.dtype),
             concentration.expand_as(n.real)]
        if self.use_peers:
            group = aligned.shape[1]
            if group == 1:
                peer = aligned
                trust = torch.zeros_like(aligned.real[..., :1])
            else:
                unit = aligned / power(aligned).clamp_min(1e-8).sqrt()
                similarity = ((unit @ unit.conj().transpose(-1, -2)) / unit.shape[-1]).real
                keep = ~torch.eye(group, dtype=torch.bool, device=y.device)[None]
                scores = (6. * similarity + 2. * concentration.transpose(1, 2)).masked_fill(~keep, -100.)
                weights = scores.softmax(-1)
                peer = weights.to(aligned.dtype) @ aligned
                trust = (weights * similarity).sum(-1, keepdim=True).clamp(0., 1.)
            f.extend((peer.real, peer.imag, trust.expand_as(aligned.real)))
        feat = torch.stack(f, 2).flatten(0, 1)
        pred = self.band(feat).unflatten(0, aligned.shape[:2])
        if self.band_arm in POLAR_ARMS:
            if component is None:
                component = "radial" if self.band_arm == "local_carrier_radial" else "joint"
            band = support * estimate
            revised = band
            if component in ("radial", "joint"):
                proposal = band * (1 + .85 * pred[:, :, 0].tanh())
                original_power = power(band)
                proposed_power = power(proposal)
                factor = (original_power.clamp_min(1e-10) / proposed_power.clamp_min(1e-10)).sqrt()
                active = (original_power > 1e-10) & (proposed_power > 1e-10)
                revised = torch.where(active, factor * proposal, band)
            if component in ("phase", "joint"):
                angle = (torch.pi / 2) * pred[:, :, 1].tanh()
                revised = revised * torch.polar(torch.ones_like(angle), angle)
            revised = torch.where(support, revised, estimate)
        elif self.phase_only:
            angle = (torch.pi / 2) * support * pred[:, :, 0].tanh()
            revised = estimate * torch.polar(torch.ones_like(angle), angle)
        else:
            edit = .7 * torch.complex(pred[:, :, 0].tanh(), pred[:, :, 1].tanh())
            original = support * estimate
            proposal = support * (estimate + edit)
            p = power(original)
            factor = (p.clamp_min(1e-10) / power(proposal).clamp_min(1e-10)).sqrt()
            active = (p > 1e-10) & (power(proposal) > 1e-10)
            revised = (1 - support.to(n.real.dtype)) * estimate + torch.where(active, factor * proposal, original)
        target = recenter(revised * noise_level * phase, -center)
        return unframe(target, rotation)


class CarrierBandRestorer(ConsistentRestorer):
    def __init__(self, arm, delay):
        if arm not in ARMS:
            raise ValueError("Unknown carrier-band architecture")
        super().__init__("paired_noise", delay, measurement=CarrierMeasurement(delay, arm))
        self.band_arm = arm


def training_loss(model, y, _second, clean, reference, signal, active, probe, forward, adjoint, ends):
    st = model(y, details=True)
    base = one_loss(model, st, y, clean, reference, signal, active, (probe, forward, adjoint), ends)
    scale = st.raw.scale
    observed = y / scale
    s = signal / scale
    rotation = carrier_frame(observed)
    exact = spectrum(observed - s, rotation)
    corrected = spectrum(observed - st.measured, rotation)
    reference = spectrum(s, rotation)
    known = top_band(reference)
    roi = known * exact
    residual = known * (corrected - exact)
    level = power(roi).detach()
    # On the influential band use matched observable noise phases as narrow-band supervision.
    wrong_unit = (corrected * exact.conj()).real / (corrected.abs() * exact.abs() + .003)
    phase_loss = (roi.abs().square() * (1 - wrong_unit)).mean(-1, keepdim=True)
    loss = ((power(residual) + .65 * phase_loss) / (.035 + level)).mean(1)
    return base + .58 * (active[:, None].to(y.real.dtype) * loss).mean()

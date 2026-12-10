"""End-to-end IQ recovery with separately supervised measurement and inverse paths."""

from typing import NamedTuple

import torch
from torch import nn
from torch.nn import functional as F


ARMS = ("clean_rhs", "spectral_metric", "innovation_trust")
TAPS = 64
WIDTH = 48


def power(x):
    return x.abs().square().mean(dim=-1, keepdim=True)


def real_dot(x, y):
    return (x.conj() * y).real.mean(dim=-1, keepdim=True)


def iq(x):
    return torch.stack((x.real, x.imag), -2)


def as_complex(x):
    return torch.complex(x[:, 0], x[:, 1])


def reflect(indices, n):
    indices = indices.remainder(2 * (n - 1))
    return torch.minimum(indices, 2 * (n - 1) - indices)


def shift(x, lag):
    indices = reflect(torch.arange(x.shape[-1], device=x.device) + lag, x.shape[-1])
    return x.index_select(1, indices)


def blocks(x):
    return x.unflatten(-1, (-1, min(x.shape[-1], 1024)))


def spectrum(x, rotation=None):
    z = blocks(x)
    return torch.fft.fft(z if rotation is None else z * rotation, norm="ortho")


def unframe(z, rotation=None):
    x = torch.fft.ifft(z, norm="ortho")
    return (x if rotation is None else x * rotation.conj()).flatten(-2)


def carrier_frame(y):
    """Estimate a shared quadratic phase only when repeated local slopes agree."""
    x = blocks(y)
    lag = 32
    pair = x[..., lag:] * x[..., :-lag].conj()
    second = pair[..., lag:] * pair[..., :-lag].conj()
    feature = second.mean(-1, keepdim=True)
    confidence = feature.abs() / second.abs().mean(-1, keepdim=True).clamp_min(1e-10)
    curvature = feature.angle() / (2 * torch.pi * lag * lag)
    aggregate = (curvature * confidence).sum(1, keepdim=True) / confidence.sum(1, keepdim=True).clamp_min(1e-8)
    trust = ((confidence.mean(1, keepdim=True) - .55) / .35).clamp(0., 1.)
    t = torch.arange(x.shape[-1], device=x.device, dtype=y.real.dtype) - (x.shape[-1] - 1) / 2
    correction = -torch.pi * t.square() * aggregate * trust
    return torch.polar(torch.ones_like(correction), correction)


class ConvStack(nn.Module):
    def __init__(self, inputs, outputs, dilations, *, spectral=False):
        super().__init__()
        self.input = nn.Conv1d(inputs, WIDTH, 5, padding=2, padding_mode="circular" if spectral else "zeros")
        self.layers = nn.ModuleList(
            nn.Sequential(nn.Conv1d(WIDTH, WIDTH, 5, padding=2 * d, dilation=d, groups=4,
                                    padding_mode="circular" if spectral else "zeros"),
                          nn.SiLU(), nn.Conv1d(WIDTH, WIDTH, 1))
            for d in dilations
        )
        self.output = nn.Conv1d(WIDTH, outputs, 1)

    def forward(self, x):
        x = F.silu(self.input(x))
        for layer in self.layers:
            x = x + .4 * layer(x)
        return self.output(F.silu(x))


class ReceiveAction:
    """Reflected FIR and pointwise widely linear receiver, with the real adjoint."""

    def __init__(self, h, main, image):
        self.n = main.shape[-1]
        self.prefix = h.shape[-1] - 1
        self.indices = reflect(torch.arange(-self.prefix, self.n, device=h.device), self.n)
        self.size = 2 * self.n
        self.response = torch.fft.fft(h, n=self.size)
        self.main, self.image = main, image

    def apply(self, x):
        z = torch.fft.ifft(torch.fft.fft(x.index_select(-1, self.indices), n=self.size)
                           * self.response)[:, self.prefix:self.prefix + self.n]
        return self.main * z + self.image * z.conj()

    def adjoint(self, y):
        z = self.main.conj() * y + self.image * y.conj()
        z = torch.fft.ifft(torch.fft.fft(F.pad(z, (self.prefix, 0)), n=self.size)
                           * self.response.conj())[:, :self.n + self.prefix]
        return torch.zeros_like(y).scatter_add(1, self.indices.expand_as(z), z)


def cg(action, w, prior, anchor, y, variance, metric, rotation):
    def precision(x):
        return unframe(metric * spectrum(x, rotation), rotation) if metric is not None else x

    e = w * action.adjoint(precision(y - action.apply(anchor))) + variance * (prior - anchor)
    r, p = e, e
    x, rr = anchor, power(e)
    for _ in range(2):
        hp = w * action.adjoint(precision(action.apply(p))) + variance * p
        a = rr / real_dot(p, hp).clamp_min(1e-11)
        x = x + a * p
        r = r - a * hp
        rr_new = power(r)
        p = r + rr_new / rr.clamp_min(1e-11) * p
        rr = rr_new
    return x


class State(NamedTuple):
    restored: torch.Tensor
    native: torch.Tensor
    scale: torch.Tensor
    measured: torch.Tensor
    coarse: torch.Tensor
    stages: tuple
    action: ReceiveAction
    noise_logit: torch.Tensor
    sync_logit: torch.Tensor
    prior_noise: torch.Tensor
    measurement_parts: tuple
    noise_fraction: torch.Tensor


class FactorizedRestorer(nn.Module):
    """Shared topology on the two native sample grids, learned from random weights."""

    def __init__(self, arm, capture_delay, phase_frame=False):
        super().__init__()
        if arm not in ARMS or capture_delay not in (0, 24):
            raise ValueError("Unknown architecture or capture aperture")
        self.arm, self.capture_delay = arm, capture_delay
        self.phase_frame = phase_frame
        self.envelope = ConvStack(7, 2, (1, 4, 16, 48))
        self.spectral = ConvStack(10, 3 if arm == "clean_rhs" else 4, (1, 4, 12), spectral=True)
        self.initial = ConvStack(8, 2, (1, 4, 16, 48))
        self.stats = nn.Sequential(nn.Linear(16, WIDTH), nn.SiLU(), nn.Linear(WIDTH, WIDTH), nn.SiLU())
        self.geometry = nn.Linear(WIDTH, 4)
        self.fir = nn.Linear(WIDTH, 2 * TAPS)
        self.receiver = ConvStack(8, 4, (1, 8, 32))
        self.prior = nn.ModuleList([ConvStack(10, 2, (1, 4, 16, 48)) for _ in range(2)])
        self.step = nn.ModuleList([nn.Sequential(nn.Linear(WIDTH + 4, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 2))
                                   for _ in range(2)])
        self.readout = nn.Sequential(nn.Linear(WIDTH + 3, WIDTH), nn.SiLU(), nn.Linear(WIDTH, 1))

    def spectrum_controls(self, y, h, floor, reference, rotation):
        observed, local, ref = (spectrum(a, rotation) for a in (y, h, reference))
        ratio = observed.abs().square() / floor[:, None]
        candidate = local.abs().square() / floor[:, None]
        difference = (local - observed).abs().square() / floor[:, None]
        ref_power = ref.abs().square() / floor[:, None]
        powers = (ratio, candidate, difference, ref_power)
        signature = F.adaptive_avg_pool1d(ratio.log1p(), 16)
        spectral_shape = F.normalize(signature - signature.mean(-1, keepdim=True), dim=-1)
        agreement = spectral_shape @ spectral_shape.transpose(-1, -2)
        trust = (5. * agreement).softmax(-1)
        group = [trust @ p for p in powers]
        rel = observed.conj() * local / floor[:, None] / ((1 + ratio) * (1 + candidate)).sqrt()
        values = torch.stack((*(p.log1p() for p in (*powers, *group)), rel.real, rel.imag), 2)
        response = self.spectral(values.flatten(0, 1)).unflatten(0, values.shape[:2])
        gain, rc, ic = response[:, :, :3].unbind(2)
        precision = .3 + 1.4 * response[:, :, 3].sigmoid() if self.arm != "clean_rhs" else None
        # Direct broadband modification is allowed through a separate complex coarse path.
        shaped = torch.complex(rc.tanh(), ic.tanh()) * (.15 * (observed.abs().square() + .05).sqrt())
        band = (torch.arange(observed.shape[-1], device=y.device) > 0).to(y.real.dtype)
        return (unframe(band * 1.3 * gain.sigmoid() * (observed - local), rotation),
                precision, unframe(shaped, rotation))

    def forward(self, received, *, details=False):
        if received.ndim != 2 or received.shape[-1] not in (256, 8192) or not received.is_complex():
            raise ValueError("Expected native complex packets of length 256 or 8192")
        scale = power(received).clamp_min(1e-12).sqrt()
        y = received / scale
        n = y.shape[-1]
        adjacent = F.pad(y[:, 1:] * y[:, :-1].conj(), (1, 0))
        envelope_features = torch.cat((iq(y), iq(adjacent), y.abs().unsqueeze(1),
                                       iq(y.square())), 1)
        prior_noise = .85 * as_complex(self.envelope(envelope_features).tanh())
        rotation = carrier_frame(y) if self.phase_frame else None
        fy = spectrum(y, rotation)
        r = fy.shape[-1]
        floor = (fy[..., (r + 2) // 3:2 * r // 3 + 1].abs().square().median(-1).values
                 .median(-1, keepdim=True).values / .69314718).clamp(1e-4, 5)
        log_floor = floor.log()
        statistics = (envelope_features.mean(-1), envelope_features.square().mean(-1).add(1e-6).sqrt())
        edge_early = y[:, :24].flip(-1)
        edge_follow = y[:, 25:49]
        edge = real_dot(edge_early, edge_follow) / (power(edge_early) * power(edge_follow)).clamp_min(1e-8).sqrt()
        summary = self.stats(torch.cat((*statistics, log_floor, edge), 1))
        sync, noise, hvar, phase = self.geometry(summary).split(1, -1)
        disturbance = noise.sigmoid()
        synchronization = sync.sigmoid()
        p = synchronization * (self.capture_delay / 24.)
        noise_edit, metric, spectral_coarse = self.spectrum_controls(y, y - prior_noise, floor, adjacent, rotation)
        measured = y - disturbance * noise_edit
        unwarped = (1. - p) * measured + p * shift(measured, self.capture_delay)
        coarse_delta = as_complex(self.initial(torch.cat((iq(y), iq(measured), iq(unwarped),
                                                          iq(spectral_coarse)), 1)).tanh())
        # Permit residual complex correction on delayed captures while preserving the measured carrier as an anchor.
        coarse = unwarped + disturbance * (.35 * coarse_delta + spectral_coarse)
        coefficients = .24 * self.fir(summary).tanh()
        re, im = coefficients.chunk(2, -1)
        first = F.one_hot(torch.zeros(len(y), device=y.device, dtype=torch.int64), TAPS).to(y.real.dtype)
        h = torch.complex(re + (1. - p) * first + p * first.roll(24, -1), im)
        # Keep the scale identifiable through the pointwise main response.
        h = h / h.norm(dim=-1, keepdim=True).clamp_min(.55)
        hvar = .045 + .8 * hvar.sigmoid()
        side_features = torch.cat((iq(y), iq(measured), iq(coarse), iq(adjacent)), 1)
        a, b, c, d = self.receiver(side_features).unbind(1)
        angle = (torch.pi * phase.tanh()) + .55 * b.tanh()
        main = torch.polar((.7 * a.tanh()).exp(), angle)
        image = .18 * torch.complex(c.tanh(), d.tanh())
        action = ReceiveAction(h, main, image)
        current = coarse
        stages, measurement_parts = [], []
        for head, controller in zip(self.prior, self.step, strict=True):
            predicted = action.apply(current)
            residual = y - predicted
            evidence_residual = measured - predicted
            innovation = action.adjoint(evidence_residual)
            gain_residual, stage_metric, _ = self.spectrum_controls(y, y - residual, floor, measured, rotation)
            stats = torch.cat((summary, power(residual).log1p(), power(innovation).log1p(),
                               power(gain_residual).log1p(), power(current - coarse).log1p()), -1)
            weight, settle = controller(stats).sigmoid().split(1, -1)
            prior = coarse + .35 * disturbance * as_complex(head(torch.cat((iq(y), iq(measured), iq(coarse),
                                                                            iq(current), iq(innovation)), 1)).tanh())
            if self.arm == "clean_rhs":
                rhs_obs = measured
                extra = None
            elif self.arm == "spectral_metric":
                # Predict positive spectral confidence on the measured innovation.
                rhs_obs = y - disturbance * weight * noise_edit
                extra = .5 * (metric + stage_metric)
            else:
                # Use reliable receiver innovation to set a real-gain direction in the latent coordinate.
                # Project out the parallel component before combining with the physical proposal.
                latent = action.adjoint(gain_residual - noise_edit)
                dp = prior - current
                along = real_dot(latent, dp) / power(dp).clamp_min(.002)
                alternative = latent - along.clamp(-2., 2.) * dp
                factor = .16 + .24 * p
                prior = prior + factor * disturbance * weight * alternative
                rhs_obs = measured
                extra = .5 * (metric + stage_metric)
            response_weight = .1 + .9 * weight * (.7 + .3 * synchronization)
            resolved = cg(action, response_weight, prior, current, rhs_obs, hvar, extra, rotation)
            update = disturbance * (.35 + .65 * settle) * (resolved - current)
            current = current + update
            stages.append(current)
            measurement_parts.append((rhs_obs, update))
        residual = measured - action.apply(current)
        ratio = real_dot(current - unwarped, coarse - unwarped)
        confidence = self.readout(torch.cat((summary, ratio, power(residual).log1p(),
                                              power(current - unwarped).log1p()), 1)).sigmoid()
        # On the observation lattice, recover only what the net measurement or inverse predicts.
        projection = action.apply(current)
        native_correction = projection - measured
        phase_reference = measured / measured.abs().clamp_min(.10)
        radial = (phase_reference.conj() * native_correction).real * phase_reference
        # Phase may change gently under support from the measured residual; avoid free phase overwrite.
        in_receiver = measured + confidence * disturbance * (.75 * radial + .25 * native_correction)
        in_source = unwarped + confidence * (current - unwarped)
        restored = (1. - p) * in_receiver + p * in_source
        if details:
            return State(restored, y, scale, measured, coarse, tuple(stages), action, noise, sync, prior_noise,
                         tuple(measurement_parts), disturbance)
        return restored * scale


def shape(x, reference):
    xf, rf = spectrum(x), spectrum(reference)
    level = rf.abs().square().mean((-1, -2), keepdim=True).clamp_min(.01)
    dr = ((xf.abs().square() / level).log1p() - (rf.abs().square() / level).log1p()).abs()
    lo = dr.mean((-1, -2)).unsqueeze(-1)
    wx = blocks(x)
    wr = blocks(reference)
    aa = wx[..., 1:] * wx[..., :-1].conj()
    bb = wr[..., 1:] * wr[..., :-1].conj()
    return lo + .4 * (aa - bb).abs().mean((-1, -2), keepdim=False)[:, None]


def normalized_loss(model, y, clean, reference, signal, is_active):
    st = model(y, details=True)
    truth_obs = signal / st.scale
    truth_clean = clean / st.scale
    truth_ref = reference / st.scale
    active = is_active[:, None].to(st.native.real.dtype)
    delay = model.capture_delay / 24.
    target = torch.lerp(truth_obs, truth_clean, delay)
    # On delayed captures the physical inverse also learns the original clean coordinate.
    x_prior = torch.lerp(truth_ref, truth_clean, delay)
    v = power(st.native - truth_obs)
    remove = st.native - st.measured
    wanted = st.native - truth_obs
    c = real_dot(remove, wanted)
    neg = F.relu(power(remove) - 2 * c)
    off = F.relu(power(remove) - c.square() / v.clamp_min(.002))
    den = .045 + v.detach()
    pre = power(st.prior_noise - wanted)
    measurement = power(st.measured - truth_obs)
    action_fit = power(st.action.apply(x_prior) - truth_obs)
    clean_error = power(st.restored - st.native)
    fidelity = power(st.restored - target) + .12 * shape(st.restored, target)
    # Probe the map at both the learned prior and the source waveform, with separate coordinate targets.
    stage = .18 * power(st.coarse - x_prior)
    for state, (rhs, update) in zip(st.stages, st.measurement_parts, strict=True):
        stage = stage + .10 * power(state - x_prior) + .05 * power(rhs - truth_obs)
        required = x_prior - (state - update)
        dose_harm = F.relu(power(update) - 2 * real_dot(update, required))
        stage = stage + .08 * dose_harm
    sync = F.binary_cross_entropy_with_logits(st.sync_logit, active, reduction="none")
    # Supervise actual disturbance level, including identity examples and low residual packets.
    noise_fraction = (v / (.08 + v)).clamp(0., .99)
    detect = (st.noise_fraction - noise_fraction).square()
    total = (fidelity + stage + .44 * action_fit + .43 * measurement / den + .16 * pre / den
             + .24 * (neg + .35 * off) / den + .30 * detect + .30 * sync
             + 2. * (1. - active) * clean_error)
    return total.mean()

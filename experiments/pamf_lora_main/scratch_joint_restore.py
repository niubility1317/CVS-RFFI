"""End-to-end native IQ restoration with a learned physical and real-gain update."""

import torch
from torch import nn
from torch.nn import functional as F


VARIANTS = ("parallel", "gain_prior", "joint_dose")
BINS = 64
STAGES = 2


def iq(z):
    return torch.stack((z.real, z.imag), 1)


def complex_channels(z):
    return torch.complex(z[:, 0], z[:, 1])


def power(z):
    return z.abs().square().mean(-1)


def dot(u, v):
    return (u.conj() * v).real.mean(-1)


def block_fft(z):
    w = F.pad(z, (0, (-z.shape[-1]) % BINS))
    return torch.fft.fft(w.unflatten(-1, (-1, BINS)), norm="ortho")


def block_back(w, length):
    return torch.fft.ifft(w, norm="ortho").flatten(-2)[..., :length]


class Channel:
    """Linear operator conditional on one packet, paired with its exact adjoint."""

    def __init__(self, coefficients, length):
        self.length = length
        self.response = torch.fft.fft(F.pad(coefficients[:, :9], (0, 2 * length - 9)))
        t = torch.linspace(-1., 1., length, dtype=coefficients.real.dtype, device=coefficients.device)
        phi = coefficients[:, 9:12].real
        angle = phi[:, :1] + phi[:, 1:2] * t + phi[:, 2:3] * t.square()
        self.rotation = torch.polar(torch.ones_like(angle), angle)
        offset = coefficients[:, 12:14].real
        where = torch.arange(length, dtype=t.dtype, device=t.device)[None] + offset[:, :1] + offset[:, 1:2] * t
        start = where.floor()
        flat = start.to(torch.int64)
        fraction = where - start
        self.first = flat.clamp(0, length - 1)
        self.second = (flat + 1).clamp(0, length - 1)
        self.first_weight = (1. - fraction) * ((flat >= 0) & (flat < length))
        self.second_weight = fraction * ((flat + 1 >= 0) & (flat + 1 < length))

    def forward(self, x):
        z = self.first_weight * x.gather(1, self.first) + self.second_weight * x.gather(1, self.second)
        z = torch.fft.ifft(torch.fft.fft(F.pad(z, (0, self.length))) * self.response)[..., :self.length]
        return self.rotation * z

    def adjoint(self, y):
        z = torch.fft.ifft(torch.fft.fft(F.pad(self.rotation.conj() * y, (0, self.length)))
                           * self.response.conj())[..., :self.length]
        out = torch.zeros_like(z).scatter_add(1, self.first, self.first_weight * z)
        return out.scatter_add(1, self.second, self.second_weight * z)


def cg(normal, rhs, x):
    error = rhs - normal(x)
    step = error
    residual = power(error)
    for _ in range(2):
        projected = normal(step)
        alpha = residual / dot(step, projected).clamp_min(1e-11)
        x = x + alpha[:, None] * step
        error = error - alpha[:, None] * projected
        new = power(error)
        step = error + (new / residual.clamp_min(1e-11))[:, None] * step
        residual = new
    return x


class ScratchRestorer(nn.Module):
    def __init__(self, variant, width=24):
        super().__init__()
        if variant not in VARIANTS:
            raise ValueError("Unknown scratch architecture")
        self.variant = variant
        self.encoder = nn.Sequential(nn.Conv1d(2, width, 7, padding=3), nn.SiLU(),
                                     nn.Conv1d(width, width, 5, dilation=4, padding=8), nn.SiLU(),
                                     nn.Conv1d(width, width, 3, dilation=16, padding=16), nn.SiLU())
        self.coarse = nn.Conv1d(width, 2, 5, padding=2)
        self.channel = nn.Sequential(nn.Linear(2 * width + 1, width), nn.SiLU(), nn.Linear(width, 24))
        self.prior = nn.Sequential(nn.Conv1d(width + 6, width, 5, padding=2), nn.SiLU(),
                                   nn.Conv1d(width, 2, 5, padding=2))
        self.gain = nn.Sequential(nn.Conv1d(7, width, 5, padding=2), nn.SiLU(),
                                  nn.Conv1d(width, 2 if variant == "gain_prior" else 1, 3, padding=1))
        self.dose = nn.Sequential(nn.Linear(2 * width + 5, width), nn.SiLU(), nn.Linear(width, 2))
        self.bypass = nn.Sequential(nn.Linear(2 * width + 2, width), nn.SiLU(), nn.Linear(width, 1))

    def get_channel(self, features, rate, n):
        rate_feature = features[:, :1] * 0 + rate
        a = self.channel(torch.cat((features, rate_feature), -1))
        taps = 0.24 * torch.complex(a[:, :9].tanh(), a[:, 9:18].tanh())
        taps = torch.cat((1. + taps[:, :1], taps[:, 1:]), 1)
        phase = .9 * a[:, 18:21].tanh()
        timing = .55 * a[:, 21:23].tanh()
        coef = torch.cat((taps, torch.complex(phase, torch.zeros_like(phase)),
                          torch.complex(timing, torch.zeros_like(timing))), 1)
        return Channel(coef, n), .20 + .80 * a[:, 23:24].sigmoid()

    def gain_edit(self, y, z, q):
        o, s, r = (block_fft(x) for x in (y, z, q))
        p, a, e = (w.abs().square() for w in (o, s, r))
        corr = s.conj() * r / ((1 + a) * (1 + e)).sqrt()
        shared = e.mean(1, keepdim=True).expand_as(e)
        features = torch.stack((p.log1p(), a.log1p(), e.log1p(), shared.log1p(),
                                corr.real, corr.imag, e / (1 + p + a)), dim=2)
        h = self.gain(features.flatten(0, 1)).unflatten(0, features.shape[:2])
        g = .65 * h[:, :, 0].tanh()
        trust = h[:, :, 1].sigmoid() if self.variant == "gain_prior" else None
        return g * r, trust

    def step_dose(self, summary, error, dp, dg, q):
        stat = torch.stack((power(error).clamp_min(1e-8).sqrt(), power(dp).clamp_min(1e-8).sqrt(), power(dg).clamp_min(1e-8).sqrt(),
                            dot(dp, dg) / ((power(dp) + 1e-8) * (power(dg) + 1e-8)).sqrt(),
                            power(q).clamp_min(1e-8).sqrt()), -1)
        return (.45 + .35 * self.dose(torch.cat((summary, stat), -1))).clamp(0., 1.)

    def joint_mix(self, op, w, error, dp, dg, dose):
        u, v = op.forward(dp), op.forward(dg)
        cross = w[:, 0] * dot(u, v)
        gu, gv = w[:, 0] * power(u), w[:, 0] * power(v)
        ridge = .25 * (gu + gv) + .002
        aa, bb = gu + ridge, gv + ridge
        ba = w[:, 0] * dot(u, error) + ridge * dose[:, 0]
        bc = w[:, 0] * dot(v, error) + ridge * dose[:, 1]
        det = (aa * bb - cross.square()).clamp_min(1e-8)
        a = ((bb * ba - cross * bc) / det).clamp(0., 1.)
        b = ((aa * bc - cross * ba) / det).clamp(0., 1.)
        # Two projected steps account for one coefficient hitting a box bound.
        l = (aa + bb).reciprocal()
        for _ in range(2):
            ga, gb = aa * a + cross * b - ba, bb * b + cross * a - bc
            a, b = (a - l * ga).clamp(0., 1.), (b - l * gb).clamp(0., 1.)
        return a[:, None] * dp + b[:, None] * dg

    def forward(self, y, rate, details=False):
        scale = power(y).clamp_min(1e-8).sqrt()[:, None]
        native = y / scale
        feature = self.encoder(iq(native))
        summary = torch.cat((feature.mean(-1), feature.square().mean(-1).add(1e-8).sqrt()), -1)
        coarse = native + .35 * complex_channels(self.coarse(feature).tanh())
        op, w = self.get_channel(summary, rate, native.shape[-1])
        rhs = op.adjoint(w * native)
        z = coarse
        traces = []
        for _ in range(STAGES):
            error = native - op.forward(z)
            q = op.adjoint(w * error)
            prior = z + .35 * complex_channels(self.prior(torch.cat((feature, iq(coarse), iq(z), iq(q)), 1)).tanh())
            gain, confidence = self.gain_edit(native, z, q)
            dg = block_back(gain, native.shape[-1])
            # Baseline normal operator is Hermitian positive definite.
            def physical(x):
                return op.adjoint(w * op.forward(x)) + .24 * x

            if self.variant == "gain_prior":
                dose = self.step_dose(summary, error, prior - z, dg, q)
                trust = .65 * dose[:, 1, None, None] * confidence
                gx = block_fft(z) + gain

                def coupled(x):
                    return physical(x) + block_back(trust * block_fft(x), x.shape[-1])

                proposed = cg(coupled, rhs + .24 * prior + block_back(trust * gx, z.shape[-1]), z)
                update = dose[:, :1] * (proposed - z)
            else:
                dp = cg(physical, rhs + .24 * prior, z) - z
                dose = self.step_dose(summary, error, dp, dg, q)
                if self.variant == "parallel":
                    update = dose[:, :1] * dp + dose[:, 1:] * dg
                else:
                    update = self.joint_mix(op, w, error, dp, dg, dose)
            if details:
                traces.append((z, update))
            z = z + update
        stats = torch.stack((power(native - op.forward(z)).clamp_min(1e-8).sqrt(), power(z - native).clamp_min(1e-8).sqrt()), -1)
        mix = (.80 + .30 * self.bypass(torch.cat((summary, stats), -1))).clamp(0., 1.)
        result = native + mix * (z - native)
        if details:
            return result, native, coarse, scale, op, traces
        return result * scale


def shape_terms(z, target):
    z, target = (F.pad(q, (0, (-q.shape[-1]) % BINS)).unflatten(-1, (-1, BINS)) for q in (z, target))
    zp, xp = power(z), power(target)
    shape = (torch.log(zp + .01) - torch.log(xp + .01)).abs().mean(-1)
    for lag in (1, 4, 16):
        a = (z[..., lag:] * z[..., :-lag].conj()).mean(-1) / (zp + .01)
        b = (target[..., lag:] * target[..., :-lag].conj()).mean(-1) / (xp + .01)
        shape = shape + (a - b).abs().mean(-1)
    return shape


def paired_phase(y, x):
    cross = (x.conj() * y).mean(-1)
    length = cross.abs()
    rotation = torch.where(length > 1e-8, cross / length.clamp_min(1e-8), torch.ones_like(cross))
    coherence = length / (power(x) * power(y)).clamp_min(1e-12).sqrt()
    return x * rotation[:, None], coherence.clamp(0., 1.)


def training_loss(model, y, x, is_clean, rate, recipe="native"):
    out, observed, coarse, scale, op, traces = model(y, rate, details=True)
    target = x / scale
    coherence = None
    if recipe == "phase_power":
        target, coherence = paired_phase(observed, target)
    valid = (~is_clean).to(x.real.dtype)
    main = power(out - target)
    clean = power(out - observed)
    operator = power(op.forward(target) - observed)
    residual = power(op.forward(out) - observed)
    shape = shape_terms(out, target)
    path = torch.zeros_like(main)
    for state, edit in traces:
        required = target - state
        size = power(required).clamp_min(.003)
        along = dot(edit, required)
        negative = F.relu(power(edit) - 2 * along)
        transverse = F.relu(power(edit) - along.square() / size)
        path = path + negative + .25 * transverse
    if coherence is not None:
        fidelity = .15 + .85 * coherence.square()
        envelope = (power(out).clamp_min(1e-8).sqrt() - power(target).clamp_min(1e-8).sqrt()).square()
        return (fidelity * (main + .14 * power(coarse - target)) + .16 * shape + .7 * envelope +
                .14 * operator + .035 * residual + .16 * valid * path +
                .04 * valid * clean + 1.5 * is_clean * clean).mean()
    return (main + .14 * power(coarse - target) + .065 * shape + .14 * operator +
            .035 * residual + .18 * valid * path + 1.5 * is_clean * clean).mean()

"""One waveform and three measured quantities, no classifier or scene metadata in forward."""
import torch
from torch import nn
from torch.nn import functional as F


def iq(z):
    return torch.view_as_real(z).transpose(1, 2).contiguous()


def complex_pair(v):
    return torch.complex(v[:, 0], v[:, 1])


def power(z):
    return z.real.square() + z.imag.square()


def delay(z, lag):
    if lag > 0:
        return F.pad(z[..., :-lag], (lag, 0))
    if lag < 0:
        return F.pad(z[..., -lag:], (0, -lag))
    return z


def gradient(z):
    return F.pad(z[..., 1:] - z[..., :-1], (0, 1))


def divergence(q):
    return F.pad(q[..., :-1], (1, 0)) - F.pad(q[..., :-1], (0, 1))


# Real-linear operator. IQ imbalance introduces a conjugate component.
LAGS = (0, -1, 1, 23, 24, 25)


def action(z, h, mirror):
    stack = torch.stack([delay(z, k) for k in LAGS], 1)
    response = (stack * h).sum(1)
    return response + mirror * response.conj()


def adjoint(q, h, mirror):
    y = q + mirror * q.conj()
    return sum(delay(v, -k) for v, k in zip((h.conj() * y[:, None]).unbind(1), LAGS))


class Residual(nn.Module):
    def __init__(self, width, dilation):
        super().__init__()
        self.op = nn.Sequential(nn.GroupNorm(8, width), nn.SiLU(),
            nn.Conv1d(width, width, 5, padding=2*dilation, dilation=dilation, groups=4),
            nn.GroupNorm(8, width), nn.SiLU(), nn.Conv1d(width, width, 1))

    def forward(self, x):
        return x + self.op(x)


def branch(width, outputs):
    net = nn.Sequential(Residual(width, 1), Residual(width, 4),
                        nn.Conv1d(width, 4*outputs, 1))
    nn.init.normal_(net[-1].weight, std=.001)
    nn.init.zeros_(net[-1].bias)
    return net


class JointIQ(nn.Module):
    def __init__(self, width=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv1d(8, width, 8, stride=4, padding=2),
                                  *[Residual(width, d) for d in (1, 2, 4, 8, 16, 32, 64, 8)])
        self.timing = nn.Sequential(nn.AdaptiveAvgPool1d(16), nn.Flatten(),
                                    nn.Linear(16*width, width), nn.SiLU(), nn.Linear(width, 2))
        self.channel = branch(width, 2*len(LAGS)+2)
        self.noise = branch(width, 3)
        self.detail = branch(width, 5)
        self.prior = nn.Sequential(nn.Conv1d(8, 48, 5, padding=2), Residual(48, 1),
                                    Residual(48, 3), nn.Conv1d(48, 2, 1))
        nn.init.zeros_(self.prior[-1].weight)
        nn.init.zeros_(self.prior[-1].bias)
        self.steps = nn.Parameter(torch.zeros(6))

    def forward(self, waveform, components="HND", aux=False):
        if waveform.ndim != 2 or waveform.shape[1] not in (256, 8192) or not waveform.is_complex():
            raise ValueError("Expected native complex packets")
        scale = power(waveform).mean(1, True).clamp_min(1e-12).sqrt()
        y = waveform / scale
        u = torch.cat([iq(y), iq(gradient(y)), iq(y * delay(y, 1).conj()),
                       iq(y * delay(y, 24).conj())], 1)
        enc = self.stem(u)
        def decode(head):
            return head(enc).reshape(len(y), -1, 4, enc.size(2)).transpose(2, 3).flatten(2)
        if "H" in components:
            logits = self.timing(enc)
            a = logits.softmax(1)
            main = torch.stack((a[:, 0], a[:, 0]*0, a[:, 0]*0, a[:, 0]*0,
                                a[:, 1], a[:, 0]*0), dim=1).unsqueeze(-1)
            c = decode(self.channel).tanh()
            h = main + .275*torch.complex(c[:, :6], c[:, 6:12])
            mirror = .16*complex_pair(c[:, -2:])
            anchor = a[:, :1]*y + a[:, 1:]*delay(y, -24)
        else:
            h = torch.zeros((len(y), 6, 1), dtype=y.dtype, device=y.device)
            h[:, 0] = 1
            mirror, anchor = torch.zeros_like(y), y
        if "N" in components:
            n = decode(self.noise)
            clean_rx = y - 2*complex_pair(n.tanh())
            logvar = n[:, 2].clamp(-7., 3.)
            weight = .1 + .9*torch.sigmoid(-logvar)
        else:
            clean_rx, weight = y, 1.
        if "D" in components:
            d = decode(self.detail)
            center = anchor + complex_pair(d.tanh())
            detail = gradient(anchor) + complex_pair(d[:, 2:4].tanh())
            reliability = .02 + .23*torch.sigmoid(d[:, 4])
        else:
            center, detail, reliability = anchor, gradient(anchor), 0.
        z = center
        # A bound on the norm of the sum of shifted diagonal operators.
        norm = (h.abs().amax(-1).sum(1, True)*(1 + mirror.abs().amax(1, True))).square()
        for step in self.steps:
            r = action(z, h, mirror) - clean_rx
            meas = adjoint(weight * r, h, mirror)
            reg = divergence(reliability * (gradient(z)-detail)) + .12*(z-center)
            prior = 0.
            if "D" in components:
                prior = .055*complex_pair(self.prior(torch.cat(
                    [iq(z), iq(meas), iq(reg), iq(z-center)], 1)).tanh())
            z = z - (1.5*step.sigmoid())*(meas+reg)/(norm+1.12) + prior
        if aux:
            if components != "HND":
                raise ValueError("Training requires all three branches")
            return z*scale, (h, mirror, logits, clean_rx, logvar, detail, scale)
        return z*scale


def paired_loss(out, state, x, s, timing):
    h, mirror, logits, clean_rx, logvar, detail, scale = state
    # Only training sees the exact noiseless received trace, original and aperture.
    e = power(clean_rx-s/scale)
    op = power(action(x, h, mirror)-s).mean()
    resid = (e * (-logvar).exp() + logvar).mean()
    return (power(out-x).mean() + .4*op + .3*e.mean() + .025*resid
            + .15*power(detail*scale-gradient(x)).mean()
            + .12*power(gradient(out)-gradient(x)).mean()
            + .18*F.cross_entropy(logits, timing))

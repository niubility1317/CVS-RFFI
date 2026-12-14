"""Paired residual signs for training only. Each forward pass takes one received IQ packet."""
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power
from measurement import NativeMeasurement, physical_loss
from fit import guide
import bindings as b

RUN = "20261215-phase1-iq-noise-wisig-lora-m8-r06"
ARMS = ("T1", "T2", "T3", "T4")
SEED = 2026121531
STEPS = 2400
EXPOSURES = 2


class LocalNoise(nn.Module):
    """Estimate the noise share of the uncorrelated power in each Fourier cell."""
    def __init__(self):
        super().__init__()
        self.map = nn.Sequential(
            nn.Conv2d(5, 24, 3, padding=1), nn.GroupNorm(4, 24), nn.SiLU(),
            nn.Conv2d(24, 24, 3, padding=(1, 3), dilation=(1, 3)), nn.SiLU(),
            nn.Conv2d(24, 1, 1))
        nn.init.zeros_(self.map[-1].weight)
        nn.init.constant_(self.map[-1].bias, -3.)
        self.windows = (64, 256)
        for n in self.windows:
            self.register_buffer(f"win{n}", torch.sin((torch.arange(n) + .5) * torch.pi / n))

    def spectrum(self, y, n):
        hop = n // 2
        blocks = F.pad(y, (hop, hop)).unfold(1, n, hop)
        return torch.fft.fft(blocks * getattr(self, f"win{n}"), norm="ortho")

    def forward(self, y):
        rms = power(y).mean(1, True).clamp_min(1e-12).sqrt()
        normalized = y / rms
        removed = torch.zeros_like(y)
        estimates = []
        for n in self.windows:
            f = self.spectrum(normalized, n)
            p = power(f)
            logp = (p + 1e-7).log()
            local = F.avg_pool2d(p[:, None], (3, 7), stride=1, padding=(1, 3),
                                 count_include_pad=False)[:, 0]
            feat = torch.stack((logp, logp - logp.mean(1, True), logp - logp.mean(2, True),
                                (local + 1e-7).log(), (p / (local + 1e-6)).clamp_max(6.)), 1)
            fraction = self.map(feat)[:, 0].sigmoid()
            estimates.append(fraction)
            hop = n // 2
            parts = torch.fft.ifft(f * fraction, norm="ortho") * getattr(self, f"win{n}")
            removed = removed + (parts[:, :-1, hop:] + parts[:, 1:, :hop]).flatten(1)
        # Apply a bounded real correction before shared complex and timing measurements.
        return y - .65 * rms * removed / len(self.windows), estimates

    def supervision(self, estimates, y, s):
        loss = 0.
        for n, fraction in zip(self.windows, estimates, strict=True):
            with torch.no_grad():
                signal = power(self.spectrum(s, n))
                noise = power(self.spectrum(y - s, n))
                target = noise / (signal + noise).clamp_min(1e-12)
            loss = loss + F.mse_loss(fraction, target)
        return loss / len(self.windows)


class PairedNoise(nn.Module):
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.base = NativeMeasurement("S3")
        self.noise = LocalNoise() if arm in ("T2", "T4") else None

    def forward(self, y, *, aux=False, omit=""):
        estimates = None
        if self.noise is not None and omit != "noise":
            y, estimates = self.noise(y)
        out = self.base(y, aux=aux, omit=omit)
        return (*out, estimates) if aux else out


def paired_loss(net, arm, ref, project, x, y, s, offset, side):
    # The two sign views are independent network inputs. The simulator trace
    # supplies a common reference only in this source-domain training function.
    views = torch.cat((y, s - (y - s)))
    z, s_hat, logits, estimates = net(views, aux=True)
    value = sum(physical_loss(a, h, l, v, x, s, offset) for a, h, l, v in
                zip(z.chunk(2), s_hat.chunk(2), logits.chunk(2), views.chunk(2))) / 2
    if estimates is not None:
        value = value + .35 * net.noise.supervision(estimates, views, torch.cat((s, s)))
    with torch.no_grad():
        ground = project(x)
        teacher, target_h = b.forward(ref, ground, side)
        conf, label = teacher.softmax(1).max(1)
        keep = conf >= .95
    features = project(z)
    pred, h = b.forward(ref, features, side)
    for pred_i, h_i, feat_i in zip(pred.chunk(2), h.chunk(2), features.chunk(2)):
        value = value + .13 * guide(pred_i, h_i, teacher, target_h) + .04 * (
            F.cross_entropy(pred_i, label, reduction="none") * keep).mean()
        value = value + .05 * F.smooth_l1_loss(feat_i, ground)
    if arm in ("T3", "T4"):
        a, c = z.chunk(2)
        ha, hc = h.chunk(2)
        value = value + .45 * power(a - c).mean() + .25 * (1 - F.cosine_similarity(ha, hc)).mean()
    return value, keep

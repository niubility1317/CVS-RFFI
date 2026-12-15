"""An IQ-only, phase-equivariant spectral filter on the two C3 innovations."""
import math
import torch
from torch import nn
from torch.nn import functional as F
from iq_inverse import power
from intervention import Intervened, intervention_loss, SEED, STEPS

RUN = "20261215-phase1-iq-spectrum-wisig-lora-m8-r14"
ARMS = ("J1", "J2", "J3", "J4")


class SpectralInnovation(nn.Module):
    """Shared complex transfer estimates. No absolute phase or dataset feature."""
    def __init__(self, arm):
        super().__init__()
        if arm not in ARMS:
            raise ValueError(arm)
        self.use_first = arm != "J2"
        self.use_second = arm != "J1"
        self.register_buffer("window", torch.sin((torch.arange(256)+.5)*math.pi/256))
        self.transfer = nn.Sequential(
            nn.Conv2d(12, 32, 3, padding=1), nn.GroupNorm(4,32), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=(1,3), dilation=(1,3)), nn.SiLU(),
            nn.Conv2d(32, 32, 3, padding=(2,1), dilation=(2,1)), nn.SiLU(),
            nn.Conv2d(32, 2, 1))
        nn.init.zeros_(self.transfer[-1].weight)
        nn.init.zeros_(self.transfer[-1].bias)

    def analysis(self, x):
        frames = F.pad(x, (128,128)).unfold(1,256,128) * self.window
        return torch.fft.fftshift(torch.fft.fft(frames, norm="ortho"), dim=-1)

    def synthesize(self, f):
        frames = torch.fft.ifft(torch.fft.ifftshift(f, dim=-1), norm="ortho") * self.window
        return (frames[:, :-1, 128:] + frames[:, 1:, :128]).flatten(1)

    @staticmethod
    def feature_maps(z, own, peer, role):
        feats = [(power(v)+1e-6).log() for v in (z, own, peer, z+own, z+peer)]
        for a, b in ((own, z), (peer, z), (own, peer)):
            cross = a * b.conj() / ((power(a)+1e-6)*(power(b)+1e-6)).sqrt()
            feats.extend((cross.real, cross.imag))
        feats.append(torch.full_like(feats[0], role))
        return torch.stack(feats, 1)

    def one(self, z, own, peer, role):
        h = .45 * self.transfer(self.feature_maps(z, own, peer, role)).tanh()
        return self.synthesize(own * torch.complex(h[:, 0], h[:, 1]))

    def forward(self, z, predicted, raw):
        base, first, second = (self.analysis(x) for x in (z, predicted, raw))
        a = self.one(base, first, second, 1.) if self.use_first else torch.zeros_like(z)
        b = self.one(base, second, first, -1.) if self.use_second else torch.zeros_like(z)
        return a, b


class SpectralDual(Intervened):
    def __init__(self, arm):
        super().__init__("E1")
        self.context.spectral = SpectralInnovation(arm)


def spectral_loss(net, arm, ref, project, x, y, s, offset, side):
    objective = "E3" if arm == "J4" else "E1"
    return intervention_loss(net, objective, ref, project, x, y, s, offset, side)

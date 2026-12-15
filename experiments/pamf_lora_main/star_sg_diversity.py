"""Fresh training-only satellite views of a source packet. No target or TX labels."""
import math

import torch

# Probability of substituting an independent online draw for the cached SG view.
MODES = {"fresh50": .50, "fresh85": .85, "echo85": .85, "plmatch": .50, "plequal": .50}


class SourceChannel:
    """Approximate post-sync residuals, interleaved with the original full simulator."""

    def __init__(self, mode, device, seed):
        self.probability = MODES[mode]
        self.main = torch.Generator(device=device).manual_seed(seed + 601)
        self.echo = (torch.Generator(device=device).manual_seed(seed + 602)
                     if mode == "echo85" else None)
        # At 1 MHz, a 1 ms correlation time is 1000 samples. The bounded
        # exponential prefix implements a stationary AR(1) without a CPU loop.
        self.t = torch.arange(8192, device=device, dtype=torch.float32)[None, :]
        self.decay = torch.exp(-self.t / 1000.)
        self.scale = math.sqrt(-math.expm1(-.002))

    def phase_process(self, n):
        u = torch.randn((n, 8192), device=self.t.device, generator=self.main)
        u[:, 1:] *= self.scale
        return self.decay * torch.cumsum(u / self.decay, dim=1)

    @torch.no_grad()
    def mix(self, clean, cached):
        if clean.shape != cached.shape or clean.shape[1:] != (2, 8192):
            raise ValueError("Expected aligned full-length source pairs")
        n = len(clean)
        device = clean.device
        draw = torch.rand((n, 2), device=device, generator=self.main)
        active = draw[:, :1] < self.probability
        # A fresh moderate-to-strong impairment, not extra noise on cached packets.
        # Retain the original cache for full propagation and severe outages.
        snr_db = 12. + 19. * draw[:, 1:]
        quality_scale = (10. ** ((20. - snr_db) / 20.)).clamp(1., 10.)
        hz = torch.randn((n, 1), device=device, generator=self.main) * 100.
        phase = quality_scale * (hz * (2 * math.pi / 1e6) * self.t
                                 + math.radians(1.) * self.phase_process(n))
        x = torch.complex(clean[:, 0], clean[:, 1])
        if self.echo is not None:
            # Weak one-sample echo with a slowly changing phase; no wrap-around.
            h = torch.rand((n, 3), device=device, generator=self.echo)
            angle = 2 * math.pi * (h[:, :1] + (h[:, 1:2] - .5) * 120. * self.t / 1e6)
            gain = .15 * h[:, 2:]
            delayed = torch.cat((torch.zeros_like(x[:, :1]), x[:, :-1]), dim=1)
            x = x + gain * torch.complex(angle.cos(), angle.sin()) * delayed
            x = x * x.abs().square().mean(1, keepdim=True).clamp_min(1e-10).rsqrt()
        x = x * torch.complex(phase.cos(), phase.sin())
        z = torch.stack((x.real, x.imag), dim=1)
        noise = torch.randn(z.shape, device=device, generator=self.main)
        z = z + noise * (10. ** (-snr_db[:, :, None] / 20.) / math.sqrt(2.))
        z = z * z.square().sum(1, keepdim=True).mean(2, keepdim=True).clamp_min(1e-10).rsqrt()
        return torch.where(active[:, :, None], z, cached), active.sum()

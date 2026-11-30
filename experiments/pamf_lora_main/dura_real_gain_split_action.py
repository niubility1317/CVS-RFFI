"""Learn phase-preserving real gains from channel fits on disjoint observation blocks."""

import torch
from torch import nn
from torch.nn import functional as F


_MAX_CHANGE = .4


def _taps(packet):
    neighbors = torch.stack((F.pad(packet[:, :-1], (1, 0)), packet,
                             F.pad(packet[:, 1:], (0, 1))), dim=-1)
    return torch.cat((neighbors, neighbors.conj()), dim=-1)


def _split(values, block):
    batch, length, *features = values.shape
    grouped = values.reshape(batch, length // (2 * block), 2, block, *features)
    return grouped.transpose(1, 2).reshape(batch, 2, length // 2, *features)


def _join(values, block):
    batch, _, length = values.shape
    return values.reshape(batch, 2, length // block, block).transpose(1, 2).reshape(batch, 2 * length)


def _fit_delta(design, residual):
    """Fit three complex main and three complex image taps around identity."""
    adjoint = design.mH / design.shape[-2]
    gram = adjoint @ design
    power = gram.diagonal(dim1=-2, dim2=-1).real.mean(-1).clamp_min(1e-8)
    eye = torch.eye(gram.shape[-1], dtype=gram.dtype, device=gram.device)
    regularized = gram + (.025 * power[..., None, None]) * eye
    rhs = adjoint @ residual.unsqueeze(-1)
    return torch.linalg.solve(regularized, rhs).squeeze(-1)


class SplitActionGain(nn.Module):
    """Predict bounded positive real FFT gains. Anchor and proposal can use all IQ.

    The observation samples entering each channel fit are disjoint. Each fit
    predicts only the opposite fold. The output is restored IQ and the maximum
    applied fractional gain change divided by .4, with zero for unchanged IQ.
    """

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Conv1d(8, 16, kernel_size=3, padding=1, padding_mode='circular'),
            nn.SiLU(),
            nn.Conv1d(16, 1, kernel_size=3, padding=1, padding_mode='circular'),
        )
        nn.init.zeros_(self.network[-1].weight)
        nn.init.zeros_(self.network[-1].bias)

    def forward(self, anchor, observed, proposal, *, block):
        if (anchor.ndim != 2 or anchor.shape != observed.shape or anchor.shape != proposal.shape or
                not all(iq.is_complex() for iq in (anchor, observed, proposal))):
            raise ValueError('Matching batches of complex packet IQ required')
        length = anchor.shape[-1]
        if not isinstance(block, int) or block < 1 or length < 2 * block or length % (2 * block):
            raise ValueError('Packets must contain complete pairs of observation blocks')

        difference = observed - anchor
        direction = proposal - anchor
        design = _split(_taps(anchor), block)
        residual = _split(difference, block)
        coefficients = _fit_delta(design, residual)
        opposite = coefficients.flip(1).unsqueeze(-1)
        held_residual = residual - (design @ opposite).squeeze(-1)
        held_direction = _split(direction, block) + (_split(_taps(direction), block) @ opposite).squeeze(-1)

        numerator = (held_residual.conj() * held_direction).real.mean(-1)
        uncertainty = held_residual.abs().square().mean(-1) * held_direction.abs().square().mean(-1)
        correlation = numerator / uncertainty.clamp_min(1e-12).sqrt()
        channels = (coefficients[:, 0] - coefficients[:, 1]).abs().square().mean(-1).log1p()
        agreement = torch.stack((correlation.mean(1), (correlation[:, 0] - correlation[:, 1]).abs(),
                                 channels), dim=1)

        signals = torch.stack((anchor, observed, _join(held_residual, block),
                               _join(held_direction, block), direction), dim=1)
        spectrum = torch.fft.fftshift(torch.fft.fft(signals, norm='ortho'), dim=-1)
        power = spectrum[:, :4].abs().square()
        scale = power[:, 1].mean(-1).clamp_min(1e-8)
        energy = (power / scale[:, None, None]).log1p()
        anchor_power = power[:, 0]
        floor = .001 * anchor_power.mean(-1, keepdim=True).clamp_min(1e-8)
        radial = ((spectrum[:, 4] * spectrum[:, 0].conj()).real / (anchor_power + floor)).tanh()
        local = F.adaptive_avg_pool1d(torch.cat((energy, radial[:, None]), dim=1), 16)
        global_context = agreement[:, :, None].expand(-1, -1, local.shape[-1])
        estimated = self.network(torch.cat((local, global_context), dim=1))
        estimate = F.interpolate(estimated, size=length, mode='linear', align_corners=False).squeeze(1)
        change = _MAX_CHANGE * estimate.tanh()

        # The correction form preserves the exact anchor at identity initialization.
        edit = torch.fft.ifft(torch.fft.ifftshift(spectrum[:, 0] * change, dim=-1), norm='ortho')
        wave = anchor + edit
        dose = torch.where(anchor_power > 0, change.abs(), 0.).amax(-1) / _MAX_CHANGE
        return wave, torch.where((wave != anchor).any(-1), dose, 0.)

"""DURA unrolling with a packet-shared, real innovation-frequency correction."""
import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.shared_scratch_relaxed_model import ScratchRelaxedDuraRealGain
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


class RealInnovation(nn.Module):
    """Share gain features over blocks; leave each block's DC bin unchanged."""

    def __init__(self):
        super().__init__()
        self.gain = nn.Sequential(
            nn.Conv1d(8, 32, 7, padding=3, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 32, 9, dilation=3, padding=12, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 1, 5, padding=2, padding_mode='circular'))
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    def forward(self, observed, estimate):
        if (observed.ndim != 2 or observed.shape != estimate.shape or not observed.is_complex()
                or observed.shape[-1] not in (256, 8192)):
            raise ValueError('Expected matching complex 256- or 8192-sample packets')
        block = min(observed.shape[-1], 1024)
        y = torch.fft.fft(observed.unflatten(-1, (-1, block)), norm='ortho')
        x = torch.fft.fft(estimate.unflatten(-1, (-1, block)), norm='ortho')
        delta = y - x
        frequencies = torch.fft.fftfreq(block, device=observed.device)
        noise = (y.abs().square()[..., frequencies.abs() >= 1/3].median(-1, keepdim=True).values / .69314718).clamp_min(1e-5)
        power = y.abs().square()/noise
        estimate_power = x.abs().square()/noise
        residual = delta.abs().square()/noise
        shared = tuple(z.mean(1, keepdim=True).expand_as(z) for z in (power, estimate_power, residual))
        features = torch.stack((power, estimate_power, residual, *shared), -2).log1p()
        relative = (x*y.conj()/noise) / ((1+power)*(1+estimate_power)).sqrt()
        features = torch.cat((features, torch.stack((relative.real, relative.imag), -2)), -2)
        logits = self.gain(features.flatten(0, 1)).unflatten(0, features.shape[:2]).squeeze(-2)
        gain = .5 * logits / (1+logits.square()).sqrt()
        mask = (frequencies != 0).to(gain.dtype)
        update = torch.fft.ifft(gain * mask * delta, norm='ortho')
        return update.flatten(-2)


class SharedInnovationDura(ScratchRelaxedDuraRealGain):
    """Shared physical solver with real correction of observation innovation."""

    def __init__(self):
        super().__init__()
        self.gain = RealInnovation()

    def forward(self, received, *, return_trajectory=False):
        """Optionally return the ordered native-scale waveforms of this forward pass."""
        if received.ndim != 2 or received.shape[-1] not in (256, 8192) or not received.is_complex():
            raise ValueError('Expected a complex 256- or 8192-sample packet')
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        observed = received/scale
        incoming = pair(observed)
        coarse = self.coarse(incoming)
        if return_trajectory:
            trajectory = {'raw': received, 'coarse': scale*complex_iq(coarse)}
        action, variance = self.estimator(incoming, coarse)
        current = coarse
        n = received.shape[-1]
        logvar = (variance.log().clamp(-16, 4)/8)[:, None, None].expand(-1, 1, n)
        for prior in self.priors:
            innovation = pair(action.adjoint(observed-action(complex_iq(current))))
            innovation = innovation/(innovation.square().mean((1, 2), keepdim=True)+1e-6).sqrt()
            proposal = coarse + SCALE*prior(torch.cat((incoming, coarse, current, innovation, logvar), 1))
            current = pair(weighted_map(action, observed, complex_iq(proposal), variance[:, None].expand_as(observed.real),
                                        steps=2, initial=complex_iq(current)))
            if return_trajectory:
                trajectory[f'map{len(trajectory)-1}'] = scale*complex_iq(current)
        estimate = complex_iq(current)
        phase = action.main/action.main.abs().clamp_min(1e-6)
        update = self.gain(observed*phase.conj(), estimate*phase.conj())
        prior = estimate + phase*update
        mapped = weighted_map(action, observed, prior, variance[:, None].expand_as(observed.real), steps=2, initial=prior)
        power = observed.abs().square().mean(-1).clamp_min(1e-12)
        residual = (observed-action(prior)).abs().square().mean(-1)/power
        correction = (mapped-prior).abs().square().mean(-1)/power
        features = torch.stack((residual, correction, variance/power), -1).clamp_min(0).log1p()
        output = scale*(prior + self.relax(features).sigmoid()*(mapped-prior))
        if return_trajectory:
            trajectory['final'] = output
            return trajectory
        return output

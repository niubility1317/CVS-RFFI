"""Use an augmented spectral inverse to refine the coarse reference of R17."""

import torch
from torch import nn
from torch.nn import functional as F

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import BANDS
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import source_proposal_loss
from experiments.pamf_r65_inference.program import reused_map
from experiments.pamf_restoration.models import complex_iq, pair, zero_output


EDIT_LIMIT = .25
COARSE_WEIGHT = .35


def mirror(spectrum):
    """Gather negative Fourier indices, leaving DC and Nyquist fixed."""
    return torch.cat((spectrum[..., :1], spectrum[..., 1:].flip(-1)), dim=-1)


def circular_coefficients(kernel, main, image, count):
    response = torch.fft.fft(kernel, n=count)
    return main.mean(-1, keepdim=True) * response, image.mean(-1, keepdim=True) * mirror(response).conj()


def solve_mirror_pairs(residual, main, image, ridge):
    """Solve the regularized 2x2 system at each k and conjugate -k."""
    a, b, c, d = main, image, mirror(image).conj(), mirror(main).conj()
    other = mirror(residual).conj()
    aa = a.abs().square() + c.abs().square()
    dd = b.abs().square() + d.abs().square()
    off = a.conj() * b + c.conj() * d
    first = a.conj() * residual + c.conj() * other
    second = b.conj() * residual + d.conj() * other
    # Expanding the determinant avoids subtracting nearly equal positive terms.
    determinant = (a * d - b * c).abs().square() + ridge * (aa + dd + ridge)
    return ((dd + ridge) * first - off * second) / determinant.clamp_min(1e-12)


def pool(waves):
    return F.avg_pool1d(waves, waves.shape[-1] // BANDS)


class MirrorWarmRecovery(TrustedStageRecovery):
    """Share the refined coarse reference across priors and keep LoRa's native-gain initial state."""

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.spectral_gain = nn.Sequential(
            nn.Conv1d(8, 32, 5, padding=2, padding_mode='circular'), nn.SiLU(),
            nn.Conv1d(32, 32, 3, padding=1, padding_mode='circular'), nn.SiLU(),
            zero_output(nn.Conv1d(32, 3, 1)),
        )

    def condition_coarse(self, observed, coarse, local, action, trust, *, trace, sigma=None):
        initial = complex_iq(coarse)
        measured_residual = observed - action(initial)
        received_spectrum, coarse_spectrum, residual_spectrum, local_direction = torch.fft.fft(
            torch.stack((observed, initial, measured_residual, local - initial), dim=1), norm='ortho').unbind(1)
        main, image = circular_coefficients(action.kernel, action.main, action.image, initial.shape[-1])
        spectra = torch.stack((received_spectrum, coarse_spectrum, residual_spectrum, local_direction), dim=1)
        relative = pool(spectra.abs().square())
        relative = relative / relative[:, :1].mean(-1, keepdim=True).clamp_min(1e-8)
        transfer = pool(torch.stack((main, image), dim=1).abs().square())
        cross = pool((coarse_spectrum.conj() * local_direction).real[:, None])
        cross = cross / pool(coarse_spectrum.abs().square()[:, None]).clamp_min(1e-8)
        noise = sigma.log().clamp(-16., 4.)[:, None, None].expand(-1, 1, BANDS) / 8.
        features = torch.cat((relative.log1p(), transfer.log1p(), cross.asinh(), noise), dim=1)
        controls = self.spectral_gain(features).tanh()
        gains = F.interpolate(controls[:, :2], size=observed.shape[-1], mode='linear', align_corners=False)
        symmetric = .5 * (gains[:, 0] + mirror(gains[:, 0]))
        ridge = (sigma[:, None] / SCALE**2 * (1.4 * symmetric).exp()).clamp_min(1e-4)
        correction = solve_mirror_pairs(residual_spectrum, main, image, ridge)
        delta = torch.fft.ifft(correction + .25 * gains[:, 1] * local_direction, norm='ortho')
        dose = (.35 + .30 * controls[:, 2].mean(-1, keepdim=True)) * trust[:, 0].clamp(0., 1.)
        delta = dose * delta
        cap = EDIT_LIMIT * initial.norm(dim=-1, keepdim=True)
        delta = delta * (cap / delta.norm(dim=-1, keepdim=True).clamp_min(1e-8)).clamp_max(1.)
        refined = initial + delta
        return pair(refined), (initial, refined) if trace else None

    def solve_stage(self, action, observed, prior, variance, context, extra_prior, *, reuse):
        if not reuse:
            return super().solve_stage(action, observed, prior, variance, context, extra_prior, reuse=False)
        if variance.shape != (len(observed),) or extra_prior is not None:
            raise ValueError('Expected scalar noise variance for the exact R07 solve')
        innovation = action.adjoint(observed - action(context))
        return reused_map(action, prior, context, variance[:, None], innovation)


def without_mirror_warm(model, received):
    return model.recover(received, enable_coarse_conditioning=False)[0]


def training_endpoints(model, teacher, left, right, clean):
    batch = len(clean)
    restored, trace = model.recover(torch.cat((left, right, clean)), trace=True)
    proposals, scale, observed, action, sigma, _, coarse_trace, _, _ = trace
    source_clean = clean.repeat(3, 1) / scale
    loss = source_proposal_loss(proposals, source_clean, observed, action, sigma, batch)
    initial, refined = coarse_trace
    target = torch.cat((source_clean[:2 * batch], initial[2 * batch:]))
    norm = source_clean.abs().square().mean(-1).clamp_min(1e-8)
    error = ((refined - target).abs().square().mean(-1) / norm).reshape(3, batch)
    first, second, intact = error
    warm_loss = (.25 * (first + second) + .5 * torch.maximum(first, second) + .25 * intact).mean()
    output = restored[0]
    return output.reshape(3, 1, batch, -1), teacher(output).reshape(3, 1, batch, -1), loss + COARSE_WEIGHT * warm_loss

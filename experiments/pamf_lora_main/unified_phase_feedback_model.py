"""Shared two-stage packet restoration with bounded phase-preserving feedback."""

import torch
from torch import nn

from experiments.pamf_action_restore.models import SCALE
from experiments.pamf_lora_main.shared_scratch_model import ComplexTFUNet, Core, PacketActionEstimator
from experiments.pamf_restoration.models import complex_iq, pair
from experiments.pamf_uncertainty_restore.models import weighted_map


class UnifiedPhaseFeedback(nn.Module):
    """Restore either registered packet length with the same IQ-only network."""

    def __init__(self, feedback: bool):
        super().__init__()
        if not isinstance(feedback, bool):
            raise ValueError("Explicit feedback setting required")
        self.feedback = feedback
        self.coarse = ComplexTFUNet()
        self.estimator = PacketActionEstimator()
        self.priors = nn.ModuleList([Core(incoming=9), Core(incoming=9)])
        self.gain = nn.Sequential(
            nn.Conv1d(4, 32, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 32, 5, padding=2, padding_mode="circular"),
            nn.SiLU(),
            nn.Conv1d(32, 1, 1),
        )
        nn.init.zeros_(self.gain[-1].weight)
        nn.init.zeros_(self.gain[-1].bias)

    @staticmethod
    def _normalized_packet(received):
        if (not isinstance(received, torch.Tensor) or received.ndim != 2
                or received.shape[0] == 0 or received.shape[-1] not in (256, 8192)
                or not received.is_complex()):
            raise ValueError("Expected a nonempty batch of complex 256- or 8192-sample packets")
        scale = received.abs().square().mean(-1, keepdim=True).clamp_min(1e-12).sqrt()
        return received / scale, scale

    def anchor_only(self, received):
        """Evaluate the learned anchor in the original packet units."""
        observed, scale = self._normalized_packet(received)
        return complex_iq(self.coarse(pair(observed))) * scale

    def _physical_step(self, prior, action, variance, logvar, observed, incoming, coarse,
                       current, feedback_delta):
        residual = pair(action.adjoint(observed - action(current)))
        residual = residual / (residual.square().mean((1, 2), keepdim=True) + 1e-6).sqrt()
        update = prior(torch.cat((incoming, coarse, pair(current), residual, logvar), dim=1))
        proposal = complex_iq(coarse + SCALE * update) + feedback_delta
        return weighted_map(action, observed, proposal, variance, steps=2, initial=current)

    def _spectral_gain(self, observed_fft, anchor_fft, physical):
        physical_fft = torch.fft.fft(physical, norm="ortho")
        features = torch.stack((
            observed_fft.abs(),
            anchor_fft.abs(),
            physical_fft.abs(),
            (anchor_fft - physical_fft).abs(),
        ), dim=1).log1p()
        return 1 + 0.25 * self.gain(features).squeeze(1).tanh()

    def forward(self, received, *, return_branches=False, physical_warmup=False):
        observed, scale = self._normalized_packet(received)
        incoming = pair(observed)
        coarse = self.coarse(incoming)
        anchor = complex_iq(coarse)
        action, variance = self.estimator(incoming, coarse)
        logvar = (variance.log().clamp(-16, 4) / 8)[:, None, None].expand(-1, 1, received.shape[-1])
        if not physical_warmup:
            observed_fft = torch.fft.fft(observed, norm="ortho")
            anchor_fft = torch.fft.fft(anchor, norm="ortho")
        zero_feedback = torch.zeros_like(anchor)
        first = self._physical_step(self.priors[0], action, variance, logvar,
                                    observed, incoming, coarse, anchor, zero_feedback)
        if physical_warmup:
            # The frozen gain is initialized to one throughout this stage.
            second = self._physical_step(self.priors[1], action, variance, logvar,
                                         observed, incoming, coarse, first, zero_feedback)
            return second * scale
        first_gain = self._spectral_gain(observed_fft, anchor_fft, first)
        # a1 - a0 in the frequency domain gives exact zero for the initial unit gain.
        delta = torch.fft.ifft((first_gain - 1) * anchor_fft, norm="ortho")
        second = self._physical_step(self.priors[1], action, variance, logvar,
                                     observed, incoming, coarse, first, float(self.feedback) * delta)
        final_gain = self._spectral_gain(observed_fft, anchor_fft, second)
        restored = torch.fft.ifft(final_gain * anchor_fft, norm="ortho") * scale
        if return_branches:
            return restored, anchor * scale, second * scale
        return restored

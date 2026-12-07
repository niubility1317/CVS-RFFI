"""Joint restore using the simulator's native receive action and nominal noise power."""

from typing import NamedTuple

import numpy as np
from scipy.sparse import block_diag
import torch
from torch import nn

from experiments.cric_dura_comparison.io import tensor

from .observation_gain import TimeFrequencyInnovationGain, rms, zero_head
from .shared_iq_restorer import TemporalResidual, periodic_innovation, solve_receive_increment


RIDGE_FLOOR = .05
INITIAL_STEPS = 12
STAGE_STEPS = 4


def complex_tensor(array, device):
    return tensor(np.ascontiguousarray(array, dtype=np.complex64).view(np.float32), device).view(torch.complex64)


class _FixedPropagation(torch.autograd.Function):
    """Differentiate the waveform using the prepacked Hermitian transpose."""

    @staticmethod
    def forward(ctx, value, matrix, adjoint):
        ctx.input_shape = value.shape
        ctx.save_for_backward(adjoint)
        return torch.sparse.mm(matrix, value.reshape(-1, 1).contiguous()).reshape_as(value)

    @staticmethod
    def backward(ctx, gradient):
        (adjoint,) = ctx.saved_tensors
        gradient = torch.sparse.mm(adjoint, gradient.resolve_conj().reshape(-1, 1).contiguous())
        return gradient.reshape(ctx.input_shape), None, None

class SimulatorAction(NamedTuple):
    """Fixed real-linear action on a batch of native complex waveforms."""

    propagation: torch.Tensor
    transposed: torch.Tensor
    main: torch.Tensor
    image: torch.Tensor

    @classmethod
    def pack(cls, actions, device):
        if not actions:
            raise ValueError("Expected at least one simulator action")
        length = len(actions[0].main)
        if any(action.propagation.shape != (length, length) or
               action.main.shape != (length,) or action.image.shape != (length,) for action in actions):
            raise ValueError("Simulator actions must share the native packet length")

        def to_tensor(matrix):
            return torch.sparse_csr_tensor(
                tensor(matrix.indptr.astype(np.int64, copy=False), device),
                tensor(matrix.indices.astype(np.int64, copy=False), device),
                complex_tensor(matrix.data, device),
                size=matrix.shape,
            )

        propagation = block_diag([action.propagation for action in actions], format="csr")
        transposed = block_diag([action.adjoint for action in actions], format="csr")
        main, image = (complex_tensor(np.stack([getattr(action, term) for action in actions]), device) for term in ("main", "image"))
        return cls(to_tensor(propagation), to_tensor(transposed), main, image)

    def apply(self, waveform):
        propagated = _FixedPropagation.apply(waveform, self.propagation, self.transposed)
        return self.main * propagated + self.image * propagated.conj()

    def adjoint(self, waveform):
        mixed = self.main.conj() * waveform + self.image * waveform.conj()
        return _FixedPropagation.apply(mixed, self.transposed, self.propagation)


class SimulatorObservation(NamedTuple):
    action: SimulatorAction
    expected_noise_power: torch.Tensor


class SimulatorStart(NamedTuple):
    action: SimulatorAction
    scale: torch.Tensor
    observed: torch.Tensor
    precision: torch.Tensor
    anchor: torch.Tensor
    initial: torch.Tensor
    noise_budget: torch.Tensor


class StageEstimate(NamedTuple):
    innovation: torch.Tensor
    disturbance: torch.Tensor
    gain_edit: torch.Tensor
    prior: torch.Tensor
    waveform: torch.Tensor

    def to_native(self, scale):
        return StageEstimate(*(value * scale for value in self))


class SimulatorRestoration(NamedTuple):
    initial: torch.Tensor
    stages: tuple[StageEstimate, StageEstimate]

    @property
    def waveform(self):
        return self.stages[-1].waveform


class SimulatorJointRestorer(nn.Module):
    """Use one exact action for projection, adjoint and both shared CG updates."""

    def __init__(self):
        super().__init__()
        width = 24
        self.disturbance = TemporalResidual(8, width, context_dilation=16)
        zero_head(self.disturbance.net[-1])
        self.prior = TemporalResidual(4, width, context_dilation=8)
        zero_head(self.prior.net[-1])
        self.real_gain = TimeFrequencyInnovationGain(128, quadrature=False)

    def physical_start(self, received, metadata):
        action, expected_noise_power = metadata
        if (received.dtype != torch.complex64 or received.ndim != 2 or received.shape != action.main.shape or
                expected_noise_power.shape != (len(received), 1)):
            raise ValueError("Expected native complex64 IQ, matching simulator actions and one noise power per packet")
        if not bool((torch.isfinite(expected_noise_power) & (expected_noise_power >= 0.)).all()):
            raise ValueError("Expected finite nonnegative nominal noise power")
        scale = rms(received)
        observed = received / scale
        nominal = expected_noise_power / scale.square()
        ridge = RIDGE_FLOOR + nominal
        precision = ridge.reciprocal()
        anchor = RIDGE_FLOOR / ridge * observed
        anchor_rhs = precision * action.adjoint(observed - action.apply(anchor))
        initial = anchor + solve_receive_increment(anchor_rhs, action, precision, INITIAL_STEPS)
        noise_budget = (2. * nominal.clamp_min(1e-12).sqrt() *
                        (expected_noise_power > 0.).to(nominal.dtype))
        return SimulatorStart(action, scale, observed, precision, anchor, initial, noise_budget)

    def solve_stage(self, start, state, observed, repeat, *, gain=True, use_prior=True,
                    use_disturbance=True, injected_disturbance=None, bound_to_innovation=False):
        action = start.action
        projected = action.apply(state)
        innovation = observed - projected
        if injected_disturbance is not None:
            if injected_disturbance.shape != observed.shape:
                raise ValueError("A source-only disturbance intervention requires one native waveform per packet")
            noise = injected_disturbance / start.scale
            gain_edit = torch.zeros_like(observed)
        elif use_disturbance:
            base_noise = start.noise_budget * self.disturbance(observed, projected, innovation, repeat)
            gain_edit = self.real_gain(projected + base_noise, base_noise) if gain else torch.zeros_like(base_noise)
            noise = base_noise + gain_edit
            budget = start.noise_budget
            if bound_to_innovation:
                budget = torch.minimum(budget, (rms(innovation) - 1e-6).clamp_min(0.))
            multiplier = (budget / rms(noise)).clamp(max=1.)
            noise = multiplier * noise
            gain_edit = multiplier * gain_edit
        else:
            noise = gain_edit = torch.zeros_like(observed)
        backprojection = action.adjoint(innovation - noise)
        if use_prior:
            evidence = (rms(backprojection) - 1e-6).clamp(0., .20)
            prior = evidence * self.prior(state, backprojection)
        else:
            prior = torch.zeros_like(state)
        rhs = start.anchor - state + prior + start.precision * backprojection
        state = state + solve_receive_increment(rhs, action, start.precision, STAGE_STEPS)
        return StageEstimate(innovation, noise, gain_edit, prior, state)

    def restore_from_start(self, start, *, gain=True, use_prior=True, use_disturbance=True, first_stage_disturbance=None):
        repeat = periodic_innovation(start.observed) if use_disturbance else None
        first = self.solve_stage(start, start.initial, start.observed, repeat, gain=gain, use_prior=use_prior,
                                 use_disturbance=use_disturbance, injected_disturbance=first_stage_disturbance)
        second = self.solve_stage(start, first.waveform, start.observed, repeat, gain=gain, use_prior=use_prior,
                                  use_disturbance=use_disturbance)
        return SimulatorRestoration(start.initial * start.scale,
                                    (first.to_native(start.scale), second.to_native(start.scale)))

    def estimate(self, received, metadata, *, gain=True, use_prior=True, use_disturbance=True):
        start = self.physical_start(received, metadata)
        return self.restore_from_start(start, gain=gain, use_prior=use_prior, use_disturbance=use_disturbance)

    def forward(self, received, metadata):
        return self.estimate(received, metadata).waveform

def source_pair_loss(model, received, clean, noiseless, metadata, *, gain=True):
    """Fit two same-action source views with independent noise in native coordinates."""
    if received.shape != (len(clean), 2, clean.shape[-1]) or noiseless.shape != clean.shape:
        raise ValueError("Expected two received source views and one common clean/noiseless pair")
    clean_power = rms(clean).square()
    estimates = tuple(model.estimate(view, metadata, gain=gain) for view in received.unbind(1))

    def relative_error(error, power):
        return (error.abs().square().mean(-1, keepdim=True) / power).mean()

    reconstruction = sum(
        relative_error(fit.waveform - clean, clean_power)
        + .25 * relative_error(fit.stages[0].waveform - clean, clean_power)
        for fit in estimates
    ) / 2.
    pair = relative_error(estimates[0].waveform - estimates[1].waveform, clean_power)
    observation = sum(
        relative_error(received[:, i] - stage.disturbance - noiseless, rms(received[:, i]).square())
        for i, fit in enumerate(estimates) for stage in fit.stages
    ) / 4.
    return reconstruction + .35 * pair + .5 * observation

"""Calibrate a two-sided observation residual inside the R07/R17 forward model."""

from time import monotonic

import torch

from experiments.pamf_lora_main.dura_real_gain_stage_trust import CALIBRATION_PERIOD, TrustedStageRecovery
from experiments.pamf_restoration.models import complex_iq


LAGS = (-3, -1, 1, 3)
ECHO_LIMIT = .30


def reflect_indices(length, device):
    lags = torch.tensor(LAGS, device=device)
    series = torch.arange(length, device=device) + lags[:, None]
    return torch.where(series < 0, -series, torch.where(series >= length, 2 * (length - 1) - series, series))


def echo_columns(value, indices):
    return value[:, indices].transpose(1, 2) - value[..., None]


def packet_echo(observed, modelled, variance, trust, indices):
    columns = echo_columns(modelled, indices)
    power = modelled.abs().square().mean(-1)
    # The ridge shares the noise units of the normalized R07 likelihood.
    ridge = (variance + .05 * power).clamp_min(1e-6)
    gram = columns.mH @ columns / columns.shape[1]
    eye = torch.eye(len(LAGS), dtype=gram.dtype, device=gram.device)
    residual = (observed - modelled)[..., None]
    rhs = columns.mH @ residual / columns.shape[1]
    coefficients = torch.linalg.solve_ex(gram + ridge[:, None, None] * eye, rhs).result.squeeze(-1)
    coefficients = coefficients * trust[:, 0, :]
    scale = (ECHO_LIMIT / coefficients.abs().sum(-1, keepdim=True).clamp_min(1e-10)).clamp_max(1.)
    return coefficients * scale


class EchoAction:
    """A reflected complex lag correction composed with a real-linear R07 action."""

    def __init__(self, base, indices, coefficients):
        self.base, self.indices, self.coefficients = base, indices, coefficients

    def __call__(self, signal):
        value = self.base(signal)
        edit = echo_columns(value, self.indices) * self.coefficients[:, None, :]
        return value + edit.sum(-1)

    def adjoint(self, signal):
        weights = self.coefficients.conj()
        flat = (signal[:, None, :] * weights[:, :, None]).flatten(1)
        indices = self.indices.flatten().expand(len(signal), -1)
        reflected = torch.zeros_like(signal).scatter_add(-1, indices, flat)
        return self.base.adjoint(signal - weights.sum(-1, keepdim=True) * signal + reflected)


class EchoRecalibratedRecovery(TrustedStageRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.register_buffer('echo_transfer', torch.zeros(len(LAGS), dtype=torch.complex64))

    def propose_echo(self, observed, coarse, local, action, sigma, trust, indices):
        reference = local if self.anchor == 'real_gain' else complex_iq(coarse)
        return packet_echo(observed, action(reference), sigma, trust, indices)

    def observation_action(self, observed, coarse, local, action, sigma, trust):
        indices = reflect_indices(observed.shape[-1], observed.device)
        coefficients = self.propose_echo(observed, coarse, local, action, sigma, trust, indices)
        return EchoAction(action, indices, coefficients * self.echo_transfer)

    @torch.no_grad()
    def calibrate(self, clean, left, right, *, per_group, smoke):
        diagnostics = super().calibrate(clean, left, right, per_group=per_group, smoke=smoke)
        begin = monotonic()
        diagnostics.update(self.fit_echo(clean, left, right, per_group=per_group, smoke=smoke),
                           echo_calibration_seconds=monotonic() - begin)
        return diagnostics

    @torch.no_grad()
    def fit_echo(self, clean, left, right, *, per_group, smoke):
        row = torch.arange(len(clean), device=clean.device)
        selected = row if smoke else row[(row % per_group) % CALIBRATION_PERIOD == 0]
        clean = clean.index_select(0, selected)
        indices = reflect_indices(clean.shape[-1], clean.device)
        gram = torch.zeros((len(LAGS), len(LAGS)), device=clean.device, dtype=torch.complex128)
        rhs = torch.zeros(len(LAGS), device=clean.device, dtype=torch.complex128)
        residual_energy = torch.zeros((), device=clean.device, dtype=torch.float64)
        batch = 16 if clean.shape[-1] == 8192 else 128
        for view in (left, right):
            for received, target in zip(view.index_select(0, selected).split(batch), clean.split(batch), strict=True):
                local, scale, observed, coarse, action, sigma = self.observation(received)
                native_local = local / scale
                trust = self.observation_trust(observed, coarse, native_local, action, sigma)
                coefficients = self.propose_echo(observed, coarse, native_local, action, sigma, trust, indices)
                source_prediction = action(target / scale)
                # Equalize per-packet energy before fitting the transferable complex factors.
                weight = observed.abs().square().mean(-1, keepdim=True).clamp_min(1e-8).rsqrt()
                design = echo_columns(source_prediction * weight, indices) * coefficients[:, None, :]
                response = (observed - source_prediction) * weight
                matrix = design.flatten(0, 1).to(torch.complex128)
                vector = response.flatten().to(torch.complex128)
                gram += matrix.mH @ matrix
                rhs += matrix.mH @ vector
                residual_energy += vector.abs().square().sum()
        ridge = .05 * gram.diagonal().real.mean().clamp_min(1e-8)
        identity = torch.eye(len(LAGS), device=clean.device, dtype=gram.dtype)
        transfer = torch.linalg.solve(gram + ridge * identity, rhs)
        transfer = transfer / transfer.abs().clamp_min(1.)
        self.echo_transfer.copy_(transfer)
        error_change = (transfer.conj() @ (gram @ transfer) - 2. * (transfer.conj() @ rhs)).real
        return dict(echo_source_rows=len(clean), echo_transfer_real=transfer.real.tolist(),
                    echo_transfer_imag=transfer.imag.tolist(),
                    echo_source_reprojection_gain=float(-error_change / residual_energy.clamp_min(1e-10)))

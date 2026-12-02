"""Calibrate the unrolled innovation strength from legal Practical source pairs."""

import torch

from experiments.pamf_lora_main.dura_real_gain_stage_conditioning import StageConditionedRecovery
from experiments.pamf_restoration.models import complex_iq


FEATURES = 12
CLEAN_QUANTILE = .95
CALIBRATION_PERIOD = 5


def energy(wave):
    return wave.abs().square().mean(-1).clamp_min(1e-10)


def packet_features(observed, coarse, local, action, variance):
    coarse = complex_iq(coarse)
    error = observed - action(coarse)
    local_error = observed - action(local)
    received_energy = energy(observed)
    columns = [x.log() - received_energy.log() for x in (
        variance.clamp_min(1e-10), energy(error), energy(local_error), energy(coarse), energy(local))]
    columns.append((error.conj() * local_error).mean(-1).real / (energy(error) * energy(local_error)).sqrt())
    for wave in (observed, error):
        for divisor in (16, 8, 4):
            lag = wave.shape[-1] // divisor
            left, right = wave[:, :-lag], wave[:, lag:]
            columns.append((left.conj() * right).mean(-1).abs() / (energy(left) * energy(right)).sqrt())
    return torch.stack(columns, dim=-1)


def calibrated_trust(features, center, direction, limit, width):
    score = (features - center) @ direction
    location = ((score - limit) / width).clamp(-8., 8.)
    return 1.35 * (7.5 * location - 4.5).sigmoid() + .001


class TrustedStageRecovery(StageConditionedRecovery):
    """Use the original R07 observation and a source-calibrated update scale."""

    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.register_buffer('feature_center', torch.zeros(FEATURES))
        self.register_buffer('feature_direction', torch.zeros(FEATURES))
        self.register_buffer('clean_limit', torch.zeros(()))
        self.register_buffer('score_width', torch.ones(()))

    def trust(self, features):
        return calibrated_trust(features, self.feature_center, self.feature_direction, self.clean_limit, self.score_width)

    def observation_trust(self, observed, coarse, local, action, sigma):
        return self.trust(packet_features(observed, coarse, local, action, sigma))[:, None, None]

    @torch.no_grad()
    def source_features(self, iq):
        result = []
        block = 32 if iq.shape[1] == 8192 else 256
        for waves in iq.split(block):
            local, scale, observed, coarse, action, sigma = self.observation(waves)
            result.append(packet_features(observed, coarse, local / scale, action, sigma))
        return torch.cat(result)

    @torch.no_grad()
    def calibrate(self, clean, left, right, *, per_group, smoke):
        pure, first, second = (self.source_features(waves) for waves in (clean, left, right))
        row = torch.arange(len(pure), device=pure.device)
        calibration = (torch.ones_like(row, dtype=torch.bool) if smoke
                       else (row % per_group) % CALIBRATION_PERIOD == 0)
        fit = torch.ones_like(calibration) if smoke else ~calibration
        negative = pure[fit].double()
        positive = torch.cat((first[fit], second[fit])).double()
        center = (negative.mean(0) + positive.mean(0)) * .5
        scale = (negative.var(0, unbiased=False) + positive.var(0, unbiased=False)).clamp_min(1e-8).sqrt()
        unit_neg, unit_pos = (x / scale for x in (negative, positive))
        mean = unit_pos.mean(0) - unit_neg.mean(0)
        a, b = (x - x.mean(0) for x in (unit_neg, unit_pos))
        covariance = (a.T @ a / len(a) + b.T @ b / len(b)) * .5
        ridge = .1 * torch.eye(FEATURES, dtype=covariance.dtype, device=covariance.device)
        direction = torch.linalg.solve(covariance + ridge, mean) / scale
        pure_score = (pure[calibration].double() - center) @ direction
        observed_score = (torch.cat((first[calibration], second[calibration])).double() - center) @ direction
        grouped = pure_score.reshape(-1, (per_group + CALIBRATION_PERIOD - 1) // CALIBRATION_PERIOD)
        limit = torch.quantile(grouped, CLEAN_QUANTILE, dim=1).max()
        width = (observed_score.median() - limit).clamp_min(.25 * observed_score.std(unbiased=False).clamp_min(.1))
        self.feature_center.copy_(center)
        self.feature_direction.copy_(direction)
        self.clean_limit.copy_(limit)
        self.score_width.copy_(width)
        clean_gate = self.trust(pure[calibration])
        practical_gate = self.trust(torch.cat((first[calibration], second[calibration])))
        return dict(source_guard_fit_rows=int(fit.sum()), source_guard_calibration_rows=int(calibration.sum()),
                    source_clean_strength_median=float(clean_gate.median()),
                    source_clean_strength_p95=float(torch.quantile(clean_gate, .95)),
                    source_practical_strength_median=float(practical_gate.median()),
                    source_guard_score_width=float(width))

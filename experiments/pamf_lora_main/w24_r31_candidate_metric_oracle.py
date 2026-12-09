"""Test whether waveform-only source objectives can select useful LoRa span corrections."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import CENTER, EDGE
from .w24_r31_candidate_span_oracle import (
    DIAGNOSTICS as SPAN_DIAGNOSTICS, MODES as SPAN_MODES, NOMINAL, RUN as SPAN_RUN,
    evaluate, fit_span, frozen_heads, runtime_config as span_runtime,
)
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_fixed_dose import unit_or


RUN = '20261209-diagnostic-lora-dura-r31-candidate-metric-s2026120773-r01'
EXTRA = ('chirp_aperture_wave', 'chirp_aperture_detail')
MODES = (*SPAN_MODES, *EXTRA)
DIAGNOSTICS = (*SPAN_DIAGNOSTICS, 'wave_before', 'wave_after', 'detail_before', 'detail_after')
REGIONS = (CENTER, EDGE, EDGE)
REGION_LAGS = ((1, 4, 16), (1, 4), (1, 4))
REGION_WEIGHTS = (.70, .15, .15)
STEP_FRACTIONS = (1., .5, .25, .12, .06, .03)
OPTIMIZER_STEPS = 8


def packet_mean(value):
    return value.flatten(1).mean(-1)


def lag_difference(signal, delay):
    return signal[..., delay:] - signal[..., :-delay]


def detail_bands(coordinates):
    """Never difference the independently sampled W24 regions across a joint."""
    return tuple(tuple(lag_difference(region, delay) for delay in lags)
                 for region, lags in zip(coordinates.split(REGIONS, -1), REGION_LAGS, strict=True))


class SourceMetrics:
    """Build only IQ-domain objectives from the source simulator's noiseless reference."""

    def __init__(self, aperture, origin, reference, nominal):
        self.aperture = aperture
        self.origin = aperture(origin)
        self.wanted = aperture(reference)
        nominal_view = aperture(nominal)
        self.axis = unit_or_per_site(self.wanted)
        self.power = packet_mean((nominal_view - self.wanted).abs().square()).clamp_min(1e-6)
        change = torch.view_as_real(((nominal_view - self.wanted) * self.axis.conj()).contiguous())
        floor = .025 * self.power[:, None, None]
        self.weight = tuple(tuple(detail.square().mean(-1).clamp_min(floor) for detail in band)
                            for band in detail_bands(change.transpose(-1, -2)))

    def waveform(self, edit):
        error = self.origin + self.aperture(edit) - self.wanted
        return packet_mean(error.abs().square()) / self.power

    def detail(self, edit):
        error = self.origin + self.aperture(edit) - self.wanted
        coordinates = torch.view_as_real((error * self.axis.conj()).contiguous()).transpose(-1, -2)
        values = detail_bands(coordinates)
        terms = []
        for band, weight, regional in zip(values, self.weight, REGION_WEIGHTS, strict=True):
            errors = [packet_mean(detail.square().mean(-1) / scale)
                      for detail, scale in zip(band, weight, strict=True)]
            terms.append(regional * sum(errors) / len(errors))
        return .25 * packet_mean(error.abs().square()) / self.power + .75 * sum(terms)


def unit_or_per_site(value):
    magnitude = value.abs()
    return torch.where(magnitude > 1e-6, value / magnitude.clamp_min(1e-6), 1.)


@torch.no_grad()
def minimize_on_span(span, objective, initial, nominal, center, radius, *, iterations=OPTIMIZER_STEPS):
    point = initial
    dose = nominal.norm(dim=-1, keepdim=True)
    for _ in range(iterations):
        anchor = point
        with torch.enable_grad():
            variable = anchor.detach().requires_grad_(True)
            value = objective(variable)
            gradient, = torch.autograd.grad(value.sum(), variable)
        best = value.detach()
        direction = unit_or(span.project(gradient), torch.zeros_like(point), minimum=1e-7)
        for fraction in STEP_FRACTIONS:
            candidate = fit_span(span, anchor - fraction * dose * direction, nominal, center, radius)
            measure = objective(candidate)
            improved = measure < best
            best = torch.where(improved, measure, best)
            point = torch.where(improved[:, None], candidate, point)
    return point


def add_metrics(span, aperture, origin, reference, initial, nominal, center, radius, active):
    objectives = SourceMetrics(aperture, origin, reference, origin + nominal)
    wave_before = objectives.waveform(initial)
    detail_before = objectives.detail(initial)
    if active.any():
        wave = minimize_on_span(span, objectives.waveform, initial, nominal, center, radius)
        detail = minimize_on_span(span, objectives.detail, initial, nominal, center, radius)
    else:
        wave = detail = initial
    after = (objectives.waveform(wave), objectives.detail(detail))
    for edit in (wave, detail):
        cap_violation = ((center + edit).norm(dim=-1) - radius > 3e-5) & active
        if (not edit.isfinite().all() or cap_violation.any() or torch.count_nonzero(edit[~active])
                or (edit.norm(dim=-1) - nominal.norm(dim=-1)).abs().max() > 3e-5
                or (edit - span.project(edit)).norm(dim=-1).max() > 4e-5):
            raise ValueError('Metric-optimized readout broke the registered direction space or native dose')
    if (after[0] > wave_before + 1e-6).any() or (after[1] > detail_before + 1e-6).any():
        raise ValueError('Accepted source metric moves must improve their own objective')
    return (wave, detail), EXTRA, torch.stack((wave_before, after[0], detail_before, after[1]), dim=-1)


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs = project / 'runs'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_candidate_metric_oracle',
              run_root=str(runs / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              source_controls_root=str(runs / SPAN_RUN))
    rt['external_releases'].append(rt['source_controls_root'])
    return rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        release(Path.cwd(), args.output, runtime_config(rt, release_commit(Path.cwd())), args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__, phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        contract = source_contract(Path(rt['source_root']))
        baseline, models = frozen_heads(rt, contract)
        predict_frozen(rt, partial(evaluate, baseline=baseline, alternatives=models, extended=add_metrics),
                       SCENES, SPAN_MODES, MODES, native_evidence=False, label='R31_CANDIDATE_METRIC',
                       control_views=SCENES, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=NOMINAL)


if __name__ == '__main__':
    main()

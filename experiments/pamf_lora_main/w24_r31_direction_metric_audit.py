"""Attribute the performance of already-frozen LoRa direction heads on source V."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, VIEWS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_aperture_writeback import ApertureMetric
from .w24_r31_aperture_writeback_audit import runtime_config as prior_runtime
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_direction_metric import (
    DIRECTION_METRIC_ARMS, DIRECTION_METRIC_MODES, REPEAT_ARM, WAVE_ARM, starting_state,
)
from .w24_r31_direction_metric_fit import frozen_refinement
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_native_transfer import native_budget
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import energy, exchange, margin_rows, orthonormal_rows, project_rows


RUN = '20261209-diagnostic-lora-dura-r31-direction-metric-sensitive-s2026120773-r01'
BASELINE = f'r31_{WAVE_ARM}_r188_first_matched'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, *(f'r31_{WAVE_ARM}_{mode}' for mode in DIRECTION_METRIC_MODES))
ARM_LABELS = ('wave', 'repeat')
MODES = (*CONTROLS, *(f'r31_{REPEAT_ARM}_{mode}' for mode in DIRECTION_METRIC_MODES[2:]), 'exact_aperture',
         *(f'{arm}_{part}' for arm in ARM_LABELS for part in ('learned_sensitive', 'learned_complement', 'exact_sensitive')))
DIAGNOSTICS = ('active_fraction', 'r188_total_error', 'r188_sensitive_error',
               *(f'{arm}_{field}' for arm in ARM_LABELS for field in ('total_error', 'sensitive_error', 'sensitive_energy')))


def swap_components(basis, legacy, candidate, desired, center, radius, active):
    donors = (candidate, legacy, desired)
    others = (legacy, candidate, candidate)
    answers = tuple(exchange(basis, inside, outside, center, radius) * active[:, None]
                    for inside, outside in zip(donors, others, strict=True))
    for answer, donor in zip(answers, donors, strict=True):
        if not answer.isfinite().all() or ((center + answer).norm(dim=-1)[active] > radius[active] + 3e-5).any():
            raise ValueError('Source sensitive component swap left the original native budget')
        torch.testing.assert_close(answer.norm(dim=-1), legacy.norm(dim=-1), atol=3e-5, rtol=5e-4)
        torch.testing.assert_close(project_rows(basis, answer), project_rows(basis, donor), atol=3e-6, rtol=5e-4)
    return answers


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _archived_parent, raw, reference, *, wave, repeat, metric):
    if reader.training or any(p.requires_grad for p in reader.parameters()):
        raise ValueError('Source sensitivity attribution requires the frozen E104 reader')
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = wave.parent.parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = (observed, anchor, base, old, radius, active)
    nominal = wave.parent.head.details(*inputs)
    origin = nominal.origin
    start = starting_state(wave.head.prior, inputs, nominal.edit, origin)
    values = wave.head.refinement(inputs, nominal.edit, origin, start)
    repeat_values = repeat.head.refinement(inputs, nominal.edit, origin, start)[2:]
    target = reference / scale - base
    first = redirect_edit(target - origin, origin, nominal.edit, base, old, radius, active)
    exact = metric.project(target, first, inputs, nominal.edit, origin, matched=True)

    if active.any():
        rows = margin_rows(reader, wave.parent.parent.aperture, base + start.legacy, base + exact, reference / scale)
        basis = orthonormal_rows(chirp_shape(rows, base[:, None].expand_as(rows))) * active[:, None, None]
    else:
        basis = torch.zeros_like(base[:, None]).expand(-1, 3, -1)

    legacy, target = start.legacy - origin, exact - origin
    directions = (values[2] - origin, repeat_values[0] - origin)
    swaps = tuple(way for direction in directions for way in swap_components(
        basis, legacy, direction, target, old + origin, radius, active))
    waves = (anchor, *(base + item for item in (*values, *repeat_values, exact)),
             *(base + origin + swap for swap in swaps))
    guesses, errors = classify_edits(reader, raw, reference, active, scale, waves, MODES)
    measurements = (active.float(), energy(legacy - target), energy(project_rows(basis, legacy - target)),
                    *(item for direction in directions for item in (
                        energy(direction - target), energy(project_rows(basis, direction - target)),
                        energy(project_rows(basis, direction - legacy)))))
    return guesses, errors, np.asarray(torch.stack(measurements, dim=-1).tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = prior_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs = project / 'runs'
    wave, repeat = (str(runs / DIRECTION_METRIC_ARMS[key]) for key in (WAVE_ARM, REPEAT_ARM))
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_direction_metric_audit',
              run_root=str(runs / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              source_controls_root=wave, wave_root=wave, repeat_root=repeat, allowed_gpus=[3])
    rt['external_releases'].extend((wave, repeat))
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
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        contract = source_contract(Path(rt['source_root']))
        wave = frozen_refinement(dict(rt, run_root=rt['wave_root'], r31_native_transfer=WAVE_ARM), contract)
        repeat = frozen_refinement(dict(rt, run_root=rt['repeat_root'], r31_native_transfer=REPEAT_ARM), contract)
        metric = ApertureMetric(wave.parent.parent.aperture)
        evaluate_case = partial(evaluate, wave=wave, repeat=repeat, metric=metric)
        predict_frozen(rt, evaluate_case, SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_DIRECTION_METRIC_SENSITIVE', control_views=VIEWS, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=BASELINE)


if __name__ == '__main__':
    main()

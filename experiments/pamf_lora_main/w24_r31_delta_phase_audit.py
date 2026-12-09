"""Measure the exact same-dose LoRa correction reachable by phase rotation."""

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
from .w24_r31_delta_phase import phase_basis, phase_coefficients, phase_teacher, phase_wave, rotate_on_cap
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_direction_metric import starting_state
from .w24_r31_direction_metric_fit import posterior_parent
from .w24_r31_direction_ranking import match
from .w24_r31_native_transfer import native_budget
from .w24_r31_physical_redraw_audit import CONTROL_MODES, runtime_config as prior_runtime
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import energy, margin_rows, orthonormal_rows


RUN = '20261209-diagnostic-lora-dura-r31-delta-phase-ceiling-s2026120773-r01'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, *CONTROL_MODES[:2])
MODES = (*CONTROLS, 'exact_phase_half', 'exact_phase_full', 'exact_general_same_dose')
DIAGNOSTICS = ('active_fraction', 'phase_rank', 'exact_residual_energy', 'phase_residual_energy',
               'sensitive_trace', 'phase_sensitive_trace')


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _unused, raw, reference, *, previous, metric):
    if reader.training or any(value.requires_grad for value in reader.parameters()):
        raise ValueError('Source phase ceiling requires a frozen W24 reader')
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    base = previous.parent.parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = observed, anchor, base, old, radius, active
    details = previous.parent.head.details(*inputs)
    nominal, origin = details.edit, details.origin
    model = starting_state(previous.head, inputs, nominal, origin)
    legacy = model.legacy
    target = reference / scale - base
    initial = match(target, origin, legacy, inputs)
    exact = metric.project(target, initial, inputs, nominal, origin, matched=True)
    basis = phase_basis(base, legacy - origin)
    coefficients, full = phase_teacher(metric, inputs, legacy, origin, basis, target)
    half = rotate_on_cap(inputs, legacy, origin, .5 * phase_wave(basis, coefficients))
    dose = (legacy - origin).norm(dim=-1)
    for candidate in (half, full, exact):
        if not candidate.isfinite().all() or (((old + candidate).norm(dim=-1) - radius)[active] > 3e-5).any():
            raise ValueError('Phase ceiling readout exceeded native budget')
        torch.testing.assert_close((candidate - origin).norm(dim=-1), dose, atol=4e-5, rtol=5e-4)
    if active.any():
        gradients = margin_rows(reader, previous.parent.parent.aperture, base + legacy, base + exact, reference / scale)
        eligible = chirp_shape(gradients, base[:, None].expand_as(gradients))
        sensitive = orthonormal_rows(eligible) * active[:, None, None]
    else:
        sensitive = torch.zeros_like(base[:, None].expand(-1, 3, -1))
    orthogonal_phase = orthonormal_rows(basis.flatten(0, 1)).reshape_as(basis)
    remaining = exact - legacy
    exact_phase = phase_coefficients(orthogonal_phase, remaining).square().sum(dim=(-2, -1))
    sensitive_phase = sum(phase_coefficients(orthogonal_phase, row).square().sum(dim=(-2, -1))
                          for row in sensitive.unbind(1))
    rank = (orthogonal_phase.abs().square().sum(dim=-1) > .5).sum(dim=(-2, -1)) * active
    points = (anchor, *(base + edit for edit in (nominal, legacy, half, full, exact)))
    predictions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    coverage = torch.stack((active.float(), rank, energy(remaining), exact_phase,
                            energy(sensitive).sum(1), sensitive_phase), dim=-1)
    return predictions, errors, np.asarray(coverage.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = prior_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_delta_phase_audit',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              fixed_noise_redraw=False, allowed_gpus=[2])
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
        previous = posterior_parent(rt, contract)
        metric = ApertureMetric(previous.parent.parent.aperture)
        predict_frozen(rt, partial(evaluate, previous=previous, metric=metric), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_DELTA_PHASE_CEILING', control_views=VIEWS,
                       diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=CONTROL_MODES[1])


if __name__ == '__main__':
    main()

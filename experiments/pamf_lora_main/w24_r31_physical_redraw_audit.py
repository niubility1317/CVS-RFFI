"""Split remaining local correction error using disjoint simulator redraw groups."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath
from typing import NamedTuple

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
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_direction_metric import starting_state
from .w24_r31_fixed_dose import redirect_edit
from .w24_r31_local_signature import (
    PHYSICAL_DIRECTION_ARM, PHYSICAL_DIRECTION_MODES, PHYSICAL_DIRECTION_RUN,
    SignatureSpace, local_refinement, readout, signature_space,
)
from .w24_r31_local_signature_audit import runtime_config as local_runtime
from .w24_r31_multiview_oracle import independent_energy, redraw_case
from .w24_r31_native_transfer import native_budget
from .w24_r31_physical_direction_fit import endpoints, frozen_physical_direction
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import margin_rows, orthonormal_rows, project_rows


RUN = '20261209-diagnostic-lora-dura-r31-physical-redraw-s2026120773-r01'
CONTROL_MODES = tuple(f'r31_{PHYSICAL_DIRECTION_ARM}_{name}' for name in PHYSICAL_DIRECTION_MODES)
BASELINE = CONTROL_MODES[1]
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, *CONTROL_MODES)
ESTIMATES = ('r188', 'r196_full')
PARTS = ('total', 'stable', 'single', 'cross')
MODES = (*CONTROLS, 'exact_local', *(f'{version}_remove_{kind}' for version in ESTIMATES for kind in ('stable', 'single')))
DIAGNOSTICS = ('active_fraction',
               *(f'{version}_{space}_{part}' for version in ESTIMATES for space in ('local', 'sensitive') for part in PARTS))


class View(NamedTuple):
    inputs: tuple
    nominal: torch.Tensor
    origin: torch.Tensor
    scale: torch.Tensor
    space: SignatureSpace
    controls: tuple
    teacher: torch.Tensor


def view_inputs(head, dura, threshold, model, metric, raw, exact):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    base = model.parent.parent(*terms)[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = (observed, anchor, base, old, radius, active)
    details = model.parent.head.details(*inputs)
    start = starting_state(model.head.prior, inputs, details.edit, details.origin)
    space = signature_space(base + start.legacy, start.carrier, base, delayed=True)
    controls = endpoints(model.head.direction, inputs, details.edit, details.origin, start, space, controls=True)
    desired = exact / scale - base
    initial = redirect_edit(desired - details.origin, details.origin, details.edit, base, old, radius, active)
    projected = metric.project(desired, initial, inputs, details.edit, details.origin, matched=True)
    teacher = readout(space, start.legacy, projected, inputs, details.origin)[0]
    return View(inputs, details.edit, details.origin, scale, space, controls, teacher)


def physical_errors(view, reference):
    # Match the primary normalization before projecting all draws into its space.
    scale = view.scale / reference.scale
    active = reference.inputs[-1][:, None]
    return torch.stack(tuple(reference.space.project((view.controls[index] - view.teacher) * scale) * active
                             for index in (1, 2)))


def components(primary, redraws):
    left, right = redraws.chunk(2, dim=0)
    left, right = left.mean(0), right.mean(0)
    return left, right, .5 * (left + right), primary - .5 * (left + right)


def build_oracles(view, primary, redraws, basis):
    left, right, stable, single = components(primary, redraws)
    endpoints, metrics = [], []
    for idx, estimate in enumerate(view.controls[1:3]):
        for part in (stable, single):
            endpoints.append(local_refinement(view.space, estimate, -part[idx], view.inputs, view.nominal,
                                              view.origin, fraction=1.))
        errors = (primary[idx], left[idx], right[idx])
        metrics.extend(independent_energy(*errors))
        metrics.extend(independent_energy(*(project_rows(basis, value) for value in errors)))
    return tuple(endpoints), tuple(metrics)


def verify(view, edits):
    _, _, base, old, radius, active = view.inputs
    dose = (view.nominal - view.origin).norm(dim=-1)
    for edit in edits:
        if not edit.isfinite().all() or ((old + edit).norm(dim=-1)[active] > radius[active] + 4e-5).any():
            raise ValueError('Redraw counterfactual exceeded the original native budget')
        torch.testing.assert_close(chirp_shape(edit, base), edit, atol=4e-6, rtol=2e-4)
        torch.testing.assert_close((edit - view.origin).norm(dim=-1), dose, atol=4e-5, rtol=5e-4)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _parent, raw, reference, *draws, model, metric):
    frame = view_inputs(head, dura, threshold, model, metric, raw, reference)
    _, _, base, _, _, active = frame.inputs
    # The phase anchor is the input-side output of the existing protected solver.
    anchor = frame.inputs[1]
    if active.any():
        if reader.training or any(value.requires_grad for value in reader.parameters()):
            raise ValueError('Sensitivity decomposition requires the frozen W24 model')
        directions = margin_rows(reader, model.parent.parent.aperture, base + frame.controls[1],
                                 base + frame.teacher, reference / frame.scale)
        basis = orthonormal_rows(chirp_shape(directions, base[:, None].expand_as(directions))) * active[:, None, None]
    else:
        basis = torch.zeros_like(base[:, None].expand(-1, 3, -1))
    primary = physical_errors(frame, frame)
    if draws:
        siblings = torch.stack(tuple(physical_errors(view_inputs(head, dura, threshold, model, metric, draw, reference),
                                                     frame) for draw in draws))
    else:
        # Clean has no added noise to redraw. Both independent means then
        # equal the primary error, including when a clean packet is active.
        siblings = torch.stack((primary, primary))
    outputs, metrics = build_oracles(frame, primary, siblings, basis)
    verify(frame, (frame.teacher, *outputs))
    points = (anchor, *(base + edit for edit in (*frame.controls, frame.teacher, *outputs)))
    prediction, errors = classify_edits(reader, raw, reference, active, frame.scale, points, MODES)
    values = torch.stack((active.float(), *metrics), dim=-1)
    return prediction, errors, np.asarray(values.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = local_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    parent = str(project / 'runs' / PHYSICAL_DIRECTION_RUN)
    rt['external_releases'].remove(rt.pop('wave_root'))
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_physical_redraw_audit',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              source_controls_root=parent, physical_root=parent, allowed_gpus=[2], fixed_noise_redraw=True)
    rt['external_releases'].append(parent)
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
        model = frozen_physical_direction(dict(rt, run_root=rt['physical_root'],
                                                r31_native_transfer=PHYSICAL_DIRECTION_ARM), contract)
        metric = ApertureMetric(model.parent.parent.aperture)
        predict_frozen(rt, partial(evaluate, model=model, metric=metric), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_PHYSICAL_REDRAW', case_generator=redraw_case,
                       control_views=VIEWS, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=BASELINE)


if __name__ == '__main__':
    main()

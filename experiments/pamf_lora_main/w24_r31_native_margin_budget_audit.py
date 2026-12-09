"""Test native-budget headroom of the source-visible decision directions."""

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
from .w24_observation_anchor_run import VIEWS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_aperture_writeback import RIDGE
from .w24_r31_consensus_fit import FrozenConsensus
from .w24_r31_delta_phase_audit import CONTROLS, frozen_setup, verify_dose
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_direction_metric import starting_state
from .w24_r31_native_transfer import realize_edit
from .w24_r31_sensitive_oracle import energy, margin_rows, orthonormal_rows, project_rows
from .w24_r31_task_visible import frozen_task_visible
from .w24_r31_visible_margin_audit import runtime_config as base_runtime
from .w24_r31_visible_residual import GUARD_ARM, TASK_VISIBLE_RUNS, visible_lift, visible_rotation, visible_teacher
from .w24_r31_visible_supervision import request_rows


RUN = '20261209-diagnostic-lora-dura-r31-native-margin-budget-s2026120773-r01'
LEARNED = 'r211_visible_full'
MODES = (*CONTROLS, LEARNED, 'sensitive_same_dose', 'sensitive_native_budget',
         'sensitive_radial_native_budget', 'exact_visible_full', 'exact_general_same_dose', 'exact_native_budget')
DIAGNOSTICS = ('active_fraction', 'decision_rank', 'baseline_dose', 'tangent_dose', 'radial_dose',
               'full_native_dose', 'baseline_w24_error', 'tangent_w24_error', 'radial_w24_error',
               'full_native_w24_error')


def ball_solution(matrix, linear, radius):
    """Minimize a positive quadratic with a Euclidean-ball constraint."""
    values, axes = torch.linalg.eigh(matrix)
    rotated = (axes.mT @ linear[..., None]).squeeze(-1)
    scale = radius.clamp_min(1e-12)
    lower = torch.zeros_like(radius)
    upper = rotated.norm(dim=-1) / scale
    unrestricted = (rotated / values).norm(dim=-1) <= radius
    for _ in range(24):
        midpoint = .5 * (lower + upper)
        exceeds = (rotated / (values + midpoint[:, None])).norm(dim=-1) > radius
        lower, upper = torch.where(exceeds, midpoint, lower), torch.where(exceeds, upper, midpoint)
    dual = torch.where(unrestricted, 0., upper)
    transformed = rotated / (values + dual[:, None])
    transformed = torch.where(radius[:, None] > 0., transformed, 0.)
    return (axes @ transformed[..., None]).squeeze(-1)


def affine_edit(metric, inputs, baseline, exact, basis):
    """Fit the exact reference while keeping the rest of the native edit fixed."""
    _, _, _, old, radius, active = inputs
    response = metric(basis).flatten(-2)
    difference = exact - baseline
    desired = metric(difference).flatten(1)
    identity = torch.eye(basis.shape[1], dtype=torch.float64, device=radius.device)
    gram = (response @ response.mH).real.double() + RIDGE * identity
    linear = ((response.conj() * desired[:, None]).real.sum(-1) +
              RIDGE * (basis.conj() * difference[:, None]).real.sum(-1)).double()
    center = old + baseline
    represented = (basis.conj() * center[:, None]).real.double().sum(-1)
    outside_energy = (energy(center.to(torch.complex128)) - represented.square().sum(-1)).clamp_min(0.)
    available = (radius.double().square() - outside_energy).clamp_min(0.).sqrt()
    shifted = linear + (gram @ represented[..., None]).squeeze(-1)
    coefficients = (ball_solution(gram, shifted, available) - represented).to(basis.real.dtype)
    candidate = baseline + (basis * coefficients[..., None]).sum(1)
    promising = active & (metric.objective(candidate, exact) < metric.objective(baseline, exact))
    return torch.where(promising[:, None], candidate, baseline)


def add_radial_axis(basis, ray):
    radial = ray - project_rows(basis, ray)
    norm = radial.norm(dim=-1, keepdim=True)
    unit = torch.where(norm > 1e-8, radial / norm.clamp_min(1e-8), 0.)
    return torch.cat((basis, unit[:, None]), dim=1)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _unused, raw, reference, *, previous, metric, network):
    inputs, scale, nominal, origin, legacy, target, general = frozen_setup(
        head, dura, reader, threshold, raw, reference, previous, metric)
    _, anchor, base, old, radius, active = inputs
    start = starting_state(previous.head, inputs, nominal, origin)
    ray = legacy - origin
    request = network(metric, inputs, origin, start)
    exact_request, visible = visible_teacher(metric, inputs, legacy, origin, target)

    def render(q):
        return visible_rotation(inputs, legacy, origin, visible_lift(metric, q, base, ray))

    learned = render(request)
    if active.any():
        gradient = margin_rows(reader, previous.parent.parent.aperture, base + learned, base + visible, reference / scale)
        directions = request_rows(metric, request, base, ray, gradient) * active[:, None, None]
        count = directions.shape[1]
        native = visible_lift(metric, directions.flatten(0, 1).reshape(-1, *request.shape[1:]),
                              base.repeat_interleave(count, 0), ray.repeat_interleave(count, 0))
        native = native.unflatten(0, (-1, count))
        wedge = orthonormal_rows(native)
        radial = add_radial_axis(wedge, ray * active[:, None])
        projected = project_rows(directions, (exact_request - request).flatten(1)).reshape_as(request)
        same_dose = render(request + projected)
        tangent = affine_edit(metric, inputs, learned, target, wedge)
        tangent_radial = affine_edit(metric, inputs, learned, target, radial)
        reachable = realize_edit(target, base, old, radius, active)
        native_full = metric.project(target, reachable, inputs, nominal, origin, matched=False)
        rank = (energy(wedge) > .5).sum(1)
    else:
        same_dose = tangent = tangent_radial = native_full = learned
        rank = torch.zeros_like(active, dtype=torch.long)
    edits = learned, same_dose, tangent, tangent_radial, visible, general, native_full
    verify_dose(inputs, origin, legacy, (learned, same_dose, visible, general))
    for candidate in (tangent, tangent_radial, native_full):
        if not candidate.isfinite().all() or (((old + candidate).norm(dim=-1) - radius)[active] > 3e-5).any():
            raise ValueError('Native margin solver exceeded the original budget')
    points = (anchor, *(base + edit for edit in (nominal, legacy, *edits)))
    predictions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    native_modes = learned, tangent, tangent_radial, native_full
    doses = tuple((edit - origin).norm(dim=-1) for edit in native_modes)
    losses = tuple(energy(metric(edit - target).flatten(1)) for edit in native_modes)
    diagnostics = torch.stack((active.float(), rank, *doses, *losses), dim=-1)
    return predictions, errors, np.asarray(diagnostics.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = base_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    parent = project / 'runs' / TASK_VISIBLE_RUNS[GUARD_ARM]
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_native_margin_budget_audit',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              margin_parent=str(parent), visible_task_parent=rt['visible_parent'])
    rt['external_releases'].append(str(parent))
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
        archived = dict(rt, run_root=rt['margin_parent'], r31_native_transfer=GUARD_ARM)
        model = frozen_task_visible(archived, contract)
        previous = FrozenConsensus(model.parent, model.head.prior).eval().requires_grad_(False)
        run = partial(evaluate, previous=previous, metric=model.head.metric, network=model.head.network)
        predict_frozen(rt, run, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_NATIVE_MARGIN_BUDGET',
                       control_views=VIEWS, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=LEARNED)


if __name__ == '__main__':
    main()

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
FIXED_AFFINE_RUN = '20261209-diagnostic-lora-dura-r31-native-margin-fixed-affine-s2026120773-r01'
LEARNED = 'r211_visible_full'
MODES = (*CONTROLS, LEARNED, 'sensitive_same_dose', 'sensitive_native_budget',
         'sensitive_radial_native_budget', 'exact_visible_full', 'exact_general_same_dose', 'exact_native_budget')
DIAGNOSTICS = ('active_fraction', 'decision_rank', 'baseline_dose', 'tangent_dose', 'radial_dose',
               'full_native_dose', 'baseline_w24_error', 'tangent_w24_error', 'radial_w24_error',
               'full_native_w24_error')
MATCHED_MODE = 'sensitive_affine_matched'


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


def quadratic(metric, baseline, exact, basis):
    response = metric(basis).flatten(-2)
    difference = exact - baseline
    desired = metric(difference).flatten(1)
    identity = torch.eye(basis.shape[1], dtype=torch.float64, device=basis.device)
    gram = (response @ response.mH).real.double() + RIDGE * identity
    linear = ((response.conj() * desired[:, None]).real.sum(-1) +
              RIDGE * (basis.conj() * difference[:, None]).real.sum(-1)).double()
    return gram, linear


def budget_in_basis(center, radius, basis):
    represented = (basis.conj() * center[:, None]).real.double().sum(-1)
    outside_energy = (energy(center.to(torch.complex128)) - represented.square().sum(-1)).clamp_min(0.)
    available = (radius.double().square() - outside_energy).clamp_min(0.).sqrt()
    return represented, available


def affine_edit(metric, inputs, baseline, exact, basis):
    """Fit the exact reference while keeping the rest of the native edit fixed."""
    _, _, _, old, radius, active = inputs
    gram, linear = quadratic(metric, baseline, exact, basis)
    represented, available = budget_in_basis(old + baseline, radius, basis)
    shifted = linear + (gram @ represented[..., None]).squeeze(-1)
    coefficients = (ball_solution(gram, shifted, available) - represented).to(basis.real.dtype)
    candidate = baseline + (basis * coefficients[..., None]).sum(1)
    promising = active & (metric.objective(candidate, exact) < metric.objective(baseline, exact))
    return torch.where(promising[:, None], candidate, baseline)


def matched_affine_edit(metric, inputs, baseline, origin, exact, basis):
    """Search equal-dose endpoints in the same three-dimensional affine subspace."""
    _, _, _, old, radius, active = inputs
    gram, linear = quadratic(metric, baseline, exact, basis)
    represented, available = budget_in_basis(old + baseline, radius, basis)
    original = (basis.conj() * (baseline - origin)[:, None]).real.double().sum(-1)
    sphere = original.norm(dim=-1, keepdim=True)
    offset = represented - original
    offset_norm = offset.norm(dim=-1, keepdim=True)
    axis = offset / offset_norm.clamp_min(1e-12)
    cap_limit = (available[:, None].square() - sphere.square() - offset_norm.square())
    cap_limit = (cap_limit / (2. * sphere * offset_norm).clamp_min(1e-12)).clamp(-1., 1.)

    steps = torch.arange(1024, dtype=torch.float64, device=basis.device)
    height = 1. - 2. * (steps + .5) / len(steps)
    azimuth = steps * (torch.pi * (3. - 5. ** .5))
    width = (1. - height.square()).sqrt()
    grid = torch.stack((width * azimuth.cos(), width * azimuth.sin(), height), dim=-1)
    grid = grid[None] * (energy(basis) > .5)[:, None]
    grid = grid / grid.norm(dim=-1, keepdim=True).clamp_min(1e-12)
    along = (grid * axis[:, None]).sum(-1, keepdim=True)
    lateral = grid - along * axis[:, None]
    boundary = (cap_limit[:, None] * axis[:, None] +
                (1. - cap_limit.square()).sqrt()[:, None] * lateral / lateral.norm(dim=-1, keepdim=True).clamp_min(1e-12))
    capped = (along > cap_limit[:, None]) & (offset_norm[:, None] > 1e-12)
    unit = torch.where(capped, boundary, grid)
    proposals = unit * sphere[:, None] - original[:, None]
    proposals = torch.cat((torch.zeros_like(proposals[:, :1]), proposals), dim=1)

    on_sphere = ((proposals + original[:, None]).norm(dim=-1) - sphere).abs() < 1e-9
    on_budget = (proposals + represented[:, None]).norm(dim=-1) <= available[:, None] + 1e-9
    score = ((proposals @ gram - 2. * linear[:, None]) * proposals).sum(-1)
    score = score.masked_fill(~(on_sphere & on_budget), torch.inf)
    score[:, 0] = 0.
    indices = score.argmin(dim=1)
    selected = proposals[torch.arange(len(score), device=score.device), indices].to(basis.real.dtype)
    candidate = baseline + (basis * selected[..., None]).sum(1)
    return torch.where(active[:, None], candidate, baseline)


def add_radial_axis(basis, ray):
    radial = ray - project_rows(basis, ray)
    norm = radial.norm(dim=-1, keepdim=True)
    unit = torch.where(norm > 1e-8, radial / norm.clamp_min(1e-8), 0.)
    return torch.cat((basis, unit[:, None]), dim=1)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, _unused, raw, reference, *, previous, metric, network, matched_affine):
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
        matched = matched_affine_edit(metric, inputs, learned, origin, target, wedge) if matched_affine else learned
        tangent_radial = affine_edit(metric, inputs, learned, target, radial)
        reachable = realize_edit(target, base, old, radius, active)
        native_full = metric.project(target, reachable, inputs, nominal, origin, matched=False)
        rank = (energy(wedge) > .5).sum(1)
    else:
        same_dose = tangent = tangent_radial = native_full = learned
        matched = learned
        rank = torch.zeros_like(active, dtype=torch.long)
    edits = learned, same_dose, tangent, tangent_radial, visible, general, native_full
    if matched_affine:
        edits += (matched,)
    verify_dose(inputs, origin, legacy, (learned, same_dose, visible, general, matched))
    for candidate in (tangent, tangent_radial, native_full):
        if not candidate.isfinite().all() or (((old + candidate).norm(dim=-1) - radius)[active] > 3e-5).any():
            raise ValueError('Native margin solver exceeded the original budget')
    points = (anchor, *(base + edit for edit in (nominal, legacy, *edits)))
    modes = (*MODES, MATCHED_MODE) if matched_affine else MODES
    predictions, errors = classify_edits(reader, raw, reference, active, scale, points, modes)
    native_modes = learned, tangent, tangent_radial, native_full
    doses = tuple((edit - origin).norm(dim=-1) for edit in native_modes)
    losses = tuple(energy(metric(edit - target).flatten(1)) for edit in native_modes)
    diagnostics = torch.stack((active.float(), rank, *doses, *losses), dim=-1)
    if matched_affine:
        matched_dose = (matched - origin).norm(dim=-1)
        matched_loss = energy(metric(matched - target).flatten(1))
        diagnostics = torch.cat((diagnostics, matched_dose[:, None], matched_loss[:, None]), dim=-1)
    return predictions, errors, np.asarray(diagnostics.tolist(), dtype=np.float64)


def runtime_config(context, commit, *, matched_affine=False):
    rt = base_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    parent = project / 'runs' / TASK_VISIBLE_RUNS[GUARD_ARM]
    run = FIXED_AFFINE_RUN if matched_affine else RUN
    rt.update(run_id=run, runner=f'{__package__}.w24_r31_native_margin_budget_audit',
              run_root=str(project / 'runs' / run), release_root=str(project / 'releases' / f'{run}-release'),
              margin_parent=str(parent), visible_task_parent=rt['visible_parent'], matched_affine=matched_affine)
    rt['external_releases'].append(str(parent))
    return rt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    parser.add_argument('--matched-affine', action='store_true')
    args = parser.parse_args()
    rt = read(args.runtime)
    matched = rt.get('matched_affine', False)
    modes = (*MODES, MATCHED_MODE) if matched else MODES
    diagnostics = (*DIAGNOSTICS, 'matched_affine_dose', 'matched_affine_w24_error') if matched else DIAGNOSTICS
    if args.phase == 'publish':
        config = runtime_config(rt, release_commit(Path.cwd()), matched_affine=args.matched_affine)
        release(Path.cwd(), args.output, config, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__, phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        contract = source_contract(Path(rt['source_root']))
        archived = dict(rt, run_root=rt['margin_parent'], r31_native_transfer=GUARD_ARM)
        model = frozen_task_visible(archived, contract)
        previous = FrozenConsensus(model.parent, model.head.prior).eval().requires_grad_(False)
        run = partial(evaluate, previous=previous, metric=model.head.metric, network=model.head.network, matched_affine=matched)
        predict_frozen(rt, run, SCENES, CONTROLS, modes, native_evidence=False, label='R31_NATIVE_MARGIN_BUDGET',
                       control_views=VIEWS, diagnostic_metrics=diagnostics)
    else:
        score(rt, scenes=SCENES, modes=modes, reference=LEARNED)


if __name__ == '__main__':
    main()

"""Measure which extra LoRa correction doses fit the native budget on source packets."""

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
from .w24_observation_anchor_run import R31_TRANSFER_RUNS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_fixed_dose import fixed_dose_teacher, inner_real, redirect_edit, unit_or
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import ARM, runtime_config as sensitivity_runtime


RUN = '20261209-diagnostic-lora-dura-r31-dose-frontier-s2026120773-r01'
LEARNED = 'native_spectral_bias_redraw'
MULTIPLIERS = (1.5, 2., 3.)
STEPS = ('15', '20', '30')
ROUTES = ('learned_ray', 'exact_ray', 'learned_budget', 'exact_budget')
MODES = (*CONTROLS, 'spectral_parent', 'spectral_original', 'fixed_direction', 'bias_one_peer', 'equal_dose_exact',
         *(f'{route}_{step}' for step in STEPS for route in ROUTES), 'exact_scale_on_learned_ray',
         'full_feasible_exact')
DIAGNOSTICS = ('active_fraction', 'nominal_dose',
               *(f'{field}_{step}' for step in STEPS for field in
                 ('ray_multiplier', 'budget_multiplier', 'ray_reached', 'budget_reached')),
               'exact_scale_multiplier')
EPS = 1e-8


def ray_limit(unit, center, radius):
    radial = inner_real(center, unit)
    slack = (radius[:, None].square() - center.norm(dim=-1, keepdim=True).square()).clamp_min(0.)
    return ((radial.square() + slack).sqrt() - radial).clamp_min(0.)


def dose_seed(origin, center, radius, nominal, multiplier, fallback):
    """Place the requested dose on the feasible spherical cap before redirecting."""
    distance = center.norm(dim=-1, keepdim=True)
    dose = torch.minimum(multiplier * nominal, distance + radius[:, None])
    axis = center / distance.clamp_min(EPS)
    radial = (radius[:, None].square() - distance.square() - dose.square())
    radial = (radial / (2. * distance * dose).clamp_min(EPS ** 2)).clamp(-1., 0.).to(origin.real.dtype)
    tangent = (1. - radial.square()).clamp_min(0.).sqrt()
    unit = torch.where(distance > EPS, radial * axis + tangent * (1j * axis), fallback)
    return origin + dose.to(origin.real.dtype) * unit, dose


def readouts(aperture, output, learned_edit, exact, inputs):
    _, _, base, old, radius, active = inputs
    origin, previous = output.origin, output.previous
    center = old + origin
    nominal = (previous - origin).norm(dim=-1, keepdim=True)
    limit = nominal.clamp_min(EPS)
    enabled = active[:, None] & (nominal > EPS)
    teacher = fixed_dose_teacher(output, inputs, exact)
    fallback = unit_or(previous - origin, torch.zeros_like(origin))
    learned, precise = (unit_or(edit - origin, fallback) for edit in (learned_edit, teacher))
    projections = (learned_edit - origin, exact - origin)
    learned_limit = ray_limit(learned, center, radius)
    paired_limit = torch.minimum(learned_limit, ray_limit(precise, center, radius))
    edits = []
    metrics = [enabled.to(nominal.dtype), nominal * enabled]
    for multiplier in MULTIPLIERS:
        requested = nominal * multiplier
        ray_dose = torch.minimum(requested, paired_limit) * enabled
        fixed_rays = tuple(origin + ray_dose.to(origin.real.dtype) * unit for unit in (learned, precise))
        seed, budget_dose = dose_seed(origin, center, radius, nominal, multiplier, fallback)
        budget = tuple(redirect_edit(proposal, origin, seed, base, old, radius, active) for proposal in projections)
        edits.extend((*fixed_rays, *budget))
        if any(((edit - origin).norm(dim=-1, keepdim=True) - budget_dose).abs().max() > 2e-5 for edit in budget):
            raise ValueError('The larger native budget did not retain its matched dose')
        metrics.extend((ray_dose / limit, budget_dose / limit * enabled,
                        (enabled & (ray_dose + 2e-5 >= requested)).to(nominal.dtype),
                        (enabled & (budget_dose + 2e-5 >= requested)).to(nominal.dtype)))

    visible_direction = aperture.aperture(learned).flatten(1)
    visible_target = aperture.aperture(exact - origin).flatten(1)
    amount = inner_real(visible_direction, visible_target) / visible_direction.norm(dim=-1, keepdim=True).square().clamp_min(EPS)
    amount = torch.minimum(amount.clamp_min(0.), learned_limit) * enabled
    edits.extend((origin + amount.to(origin.real.dtype) * learned, exact))
    metrics.append(amount / limit)
    return teacher, tuple(edits), torch.cat(metrics, dim=1)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, fixed, learned):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    inputs = (observed, anchor, base, old, radius, active)
    output = fixed.details(*inputs)
    predicted = learned(*inputs)
    exact = realize_edit(reference / scale - base, base, old, radius, active)
    teacher, edits, metrics = readouts(parent.aperture, output, predicted, exact, inputs)
    updates = (output.origin, output.previous, output.edit, predicted, teacher, *edits)
    if any((not edit.isfinite().all()
            or ((base + edit - anchor).norm(dim=-1) - .5 * removed.norm(dim=-1)).max() > 2e-5) for edit in updates):
        raise ValueError('A dose-frontier readout broke the native correction budget')
    points = (anchor, *controls[-3:], *(base + edit for edit in updates))
    decisions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    return decisions, errors, np.asarray(metrics.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = sensitivity_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    frozen_bias = str(project / 'runs' / R31_TRANSFER_RUNS[LEARNED])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_dose_frontier_oracle',
              run_root=str(project / 'runs' / RUN), release_root=str(project / 'releases' / f'{RUN}-release'),
              allowed_gpus=[3], fixed_bias_parent=rt['fixed_checkpoint'], learned_checkpoint=frozen_bias)
    rt['external_releases'].append(frozen_bias)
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
        fixed = frozen_transfer(dict(rt, run_root=rt['fixed_checkpoint'], r31_native_transfer=ARM), contract).head
        learned = frozen_transfer(dict(rt, run_root=rt['learned_checkpoint'], r31_native_transfer=LEARNED), contract).head
        predict_frozen(rt, partial(evaluate, fixed=fixed, learned=learned), SCENES, CONTROLS, MODES,
                       native_evidence=False, label='R31_DOSE_FRONTIER', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='bias_one_peer')


if __name__ == '__main__':
    main()

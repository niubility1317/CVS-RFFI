"""Compare independent fixed-action observations and restored outputs at one native dose."""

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
from .w24_factor_audit import trace_components
from .w24_observation_anchor_run import source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import chirp_shape, keep_low_noise
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_fixed_dose import fixed_dose_teacher, redirect_edit
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_sensitive_oracle import (
    ARM, margin_rows, orthonormal_rows, project_rows, runtime_config as sensitivity_runtime,
)


RUN = '20261209-diagnostic-lora-dura-r31-fixed-dose-multiview-s2026120773-r01'
DRAWS = 8
SIZES = (1, 2, 4, 8)
MODES = (
    *CONTROLS, 'spectral_parent', 'spectral_original', 'fixed_direction', 'equal_dose_exact',
    *(f'average_received_{n}' for n in SIZES), *(f'average_restored_{n}' for n in SIZES),
    'restore_average_received_8', 'remove_repeatable_error',
)
DIAGNOSTICS = (
    'active_fraction', 'draws_per_packet',
    *(f'{family}_{component}_error' for family in ('native_shape', 'sensitive')
      for component in ('total', 'repeatable', 'single_draw', 'cross')),
    *(f'{family}_mean_error' for family in ('received', 'restored')),
)


def redraw_case(namespace, scene, packet):
    physical, receiver, original = packet
    if scene == 'clean':
        return original, original
    raw, exact, _, *draws = trace_components(original, scene, receiver, physical, namespace, redraw=DRAWS)
    return raw, exact.astype(np.complex64), *draws


def average_prefixes(values):
    return tuple(values[:count].mean(dim=0) for count in SIZES)


def independent_energy(primary, left, right):
    """Split error energy with two disjoint redraw means to remove finite-mean bias."""
    private_left, private_right = primary - left, primary - right
    repeatable = (left.conj() * right).real.mean(-1)
    private = (private_left.conj() * private_right).real.mean(-1)
    cross = (private_left.conj() * right + private_right.conj() * left).real.mean(-1)
    return primary.abs().square().mean(-1), repeatable, private, cross


def restored_physical(raw, candidate, scale, active):
    return keep_low_noise(raw, candidate * scale, active)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *draws, fixed):
    def evaluate_one(wave):
        packet_terms, packet_scale = r31_terms(dura, head, threshold, wave)
        observed, _, anchor, removed, active = packet_terms
        baseline = parent(*packet_terms)
        base = baseline[-2]
        old, radius = native_budget(base, anchor, removed)
        args = (observed, anchor, base, old, radius, active)
        output = fixed.details(*args)
        return packet_terms, packet_scale, baseline, args, output

    def restore(wave):
        _, scale, _, inputs, output = evaluate_one(wave)
        return restored_physical(wave, inputs[2] + output.edit, scale, inputs[-1])

    terms, scale, controls, args, output = evaluate_one(raw)
    _, _, anchor, removed, active = terms
    _, _, base, old, radius, _ = args
    origin = output.origin
    start = base + origin
    reference_norm = reference / scale
    exact = realize_edit(reference_norm - base, base, old, radius, active)
    feasible = fixed_dose_teacher(output, args, exact)
    baseline_modes = (origin, output.previous, output.edit, feasible)
    if draws:
        primary = restored_physical(raw, base + output.edit, scale, active)
        observations = torch.stack(draws)
        restored = torch.stack(tuple(restore(draw) for draw in draws))
        raw_means, restored_means = average_prefixes(observations), average_prefixes(restored)
        average_then_restore = restore(raw_means[-1])
        unbiased = reference + primary - restored_means[-1]
        variants = (*raw_means, *restored_means, average_then_restore, unbiased)
        variants = tuple(redirect_edit(wave / scale - start, origin, output.previous, base, old, radius, active)
                         for wave in variants)

        left, right = restored.chunk(2, dim=0)
        errors = tuple(chirp_shape((wave - reference) / scale, base) * active[:, None]
                       for wave in (primary, left.mean(0), right.mean(0)))
        if active.any():
            aperture = parent.aperture
            gradients = margin_rows(reader, aperture, start, base + feasible, reference_norm)
            basis = orthonormal_rows(chirp_shape(gradients, base[:, None].expand_as(gradients)))
            basis = basis * active[:, None, None]
            sensitive = tuple(project_rows(basis, error) for error in errors)
        else:
            sensitive = errors
        mean_errors = tuple(((wave - reference) / scale).abs().square().mean(-1)
                            for wave in (raw_means[-1], restored_means[-1]))
        metrics = torch.stack((active.float(), torch.full_like(active, len(draws), dtype=torch.float32),
                               *independent_energy(*errors), *independent_energy(*sensitive), *mean_errors), dim=-1)
    else:
        variants = (output.edit,) * (2 * len(SIZES) + 2)
        metrics = scale.new_zeros((len(scale), len(DIAGNOSTICS)))

    updates = (*baseline_modes, *variants)
    dose = packet_norm(output.previous - origin)
    for edit in updates[1:]:
        if (not edit.isfinite().all() or (packet_norm(edit - origin) - dose).abs().max() > 2e-5
                or (packet_norm(base + edit - anchor) - .5 * packet_norm(removed)).max() > 2e-5):
            raise ValueError('Multi-observation source readout broke same-dose or native budget')
    points = (anchor, *controls[-3:], *(base + edit for edit in updates))
    decisions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    return decisions, errors, np.asarray(metrics.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = sensitivity_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_multiview_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[4], fixed_noise_redraw=True)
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
        predict_frozen(rt, partial(evaluate, fixed=fixed), SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_MULTIVIEW_ORACLE', case_generator=redraw_case, diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='fixed_direction')


if __name__ == '__main__':
    main()

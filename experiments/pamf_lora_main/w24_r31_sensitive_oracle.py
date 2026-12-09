"""Attribute fixed-dose LoRa restoration using frozen source decision margins."""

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
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import CENTER, packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_fixed_dose import fixed_dose_teacher, redirect_increment
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_packet_spectral_oracle import runtime_config as spectral_runtime
from .w24_r31_residual_split_fit import r31_terms


RUN = '20261209-diagnostic-lora-dura-r31-fixed-dose-sensitive-s2026120773-r01'
ARM = 'native_spectral_fixed_dose_structure'
RIVALS = 3
MODES = (
    *CONTROLS, 'spectral_parent', 'spectral_original', 'fixed_direction', 'equal_dose_exact',
    'original_exact_sensitive', 'original_exact_orthogonal', 'fixed_exact_sensitive', 'fixed_exact_orthogonal',
    'original_fixed_sensitive', 'original_fixed_orthogonal',
)
DIAGNOSTICS = (
    'active_fraction', 'sensitive_rank', 'exact_energy', 'exact_sensitive_energy',
    'original_sensitive_error', 'fixed_sensitive_error', 'original_orthogonal_error', 'fixed_orthogonal_error',
    'original_alignment', 'fixed_alignment', 'original_sensitive_alignment', 'fixed_sensitive_alignment',
)


def reader_input(aperture, full):
    signal = aperture.aperture(full)
    rms = signal[..., :CENTER].abs().square().mean(dim=(-2, -1), keepdim=True).clamp_min(1e-24).sqrt()
    signal = signal / rms
    return torch.stack((signal.real, signal.imag), dim=-2)


def integrated_rows(base, feasible, components):
    """Use Simpson's rule to integrate each scalar derivative along the IQ segment."""
    with torch.enable_grad():
        points = torch.stack((base, (base + feasible) * .5, feasible)).detach().requires_grad_(True)
        values = components(points.flatten(0, 1)).sum(dim=0).unbind()
        directions = []
        for index, value in enumerate(values):
            grad, = torch.autograd.grad(value, points, retain_graph=index + 1 < len(values))
            directions.append((grad[0] + 4. * grad[1] + grad[2]) / 6.)
    return torch.stack(directions, dim=1)


def margin_rows(reader, aperture, base, feasible, reference, *, labels=None):
    """Three source-reference class margins integrated over the feasible IQ segment."""
    with torch.no_grad():
        reference_class = (reader(reader_input(aperture, reference))[0].argmax(dim=1, keepdim=True)
                           if labels is None else labels[:, None])
        baseline = reader(reader_input(aperture, base))[0]
        rivals = baseline.scatter(1, reference_class, -torch.inf).topk(RIVALS, dim=1).indices

    def components(points):
        logits = reader(reader_input(aperture, points))[0].unflatten(0, (3, len(base)))
        authoritative = logits.gather(-1, reference_class[None].expand(3, -1, -1))
        alternatives = logits.gather(-1, rivals[None].expand(3, -1, -1))
        return (authoritative - alternatives).flatten(0, 1)

    return integrated_rows(base, feasible, components)


def orthonormal_rows(directions):
    """Build an orthonormal real basis for the complex native gradient rows."""
    magnitude = directions.norm(dim=-1, keepdim=True)
    units = (directions / magnitude.amax(dim=1, keepdim=True).clamp_min(1e-12)).to(torch.complex128)
    quadrature = torch.view_as_real(units.contiguous()).flatten(-2)
    gram = quadrature @ quadrature.mT
    values, vectors = torch.linalg.eigh(gram)
    valid = values > values.amax(dim=-1, keepdim=True).clamp_min(1e-12) * 1e-5
    inverse = torch.where(valid, values.clamp_min(1e-12).rsqrt(), 0.)
    weights = (inverse[..., None] * vectors.mT).to(units.dtype)
    return (weights @ units).to(directions.dtype)


def project_rows(rows, wave):
    coordinate = (rows.conj() * wave[:, None]).real.sum(dim=-1)
    return (rows * coordinate[..., None]).sum(dim=1)


def exchange(rows, sensitive_donor, other_donor, center, radius):
    """Preserve one feasible sensitive projection and exchange the orthogonal direction."""
    sensitive = project_rows(rows, sensitive_donor)
    center_sensitive = project_rows(rows, center)
    remaining_radius = (radius.square() - packet_norm(center_sensitive + sensitive).square()).clamp_min(0.).sqrt()
    other = other_donor - project_rows(rows, other_donor)
    rest = redirect_increment(other, sensitive_donor - sensitive, center - center_sensitive, remaining_radius)
    return sensitive + rest


def energy(wave):
    return wave.abs().square().sum(dim=-1)


def cosine(left, right):
    dot = (left.conj() * right).real.sum(dim=-1)
    return dot / (packet_norm(left) * packet_norm(right)).clamp_min(1e-12)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, fixed, build_rows=margin_rows):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    args = (observed, anchor, base, old, radius, active)
    output = fixed.details(*args)
    origin = output.origin
    teacher = realize_edit(reference / scale - base, base, old, radius, active)
    exact = fixed_dose_teacher(output, args, teacher)
    original, adjusted, oracle = (edit - origin for edit in (output.previous, output.edit, exact))
    aperture = parent.aperture
    if active.any():
        gradients = build_rows(reader, aperture, base + origin, base + exact, reference / scale)
        gradients = chirp_shape(gradients, base[:, None].expand_as(gradients))
        rows = orthonormal_rows(gradients) * active[:, None, None]
    else:
        rows = torch.zeros_like(base[:, None].expand(-1, RIVALS, -1))
    center = old + origin
    pairings = ((oracle, original), (original, oracle), (oracle, adjusted), (adjusted, oracle),
                (adjusted, original), (original, adjusted))
    edits = tuple(exchange(rows, first, other, center, radius) for first, other in pairings)
    dose = packet_norm(original)
    cap = .5 * packet_norm(removed)
    for edit, first in zip(edits, (first for first, _ in pairings), strict=True):
        if (not edit.isfinite().all() or (packet_norm(edit) - dose).abs().max() > 2e-5
                or (packet_norm(base + origin + edit - anchor) - cap).max() > 2e-5
                or packet_norm(project_rows(rows, edit - first)).max() > 2e-5):
            raise ValueError('Sensitive exchange violated the fixed native dose, budget or projection')
    points = (anchor, *controls[-3:], *(base + origin + delta for delta in
                                       (torch.zeros_like(origin), original, adjusted, oracle, *edits)))
    decisions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    full_sensitive, old_sensitive, new_sensitive = (project_rows(rows, wave) for wave in (oracle, original, adjusted))
    sensitive_errors = (old_sensitive - full_sensitive, new_sensitive - full_sensitive)
    geometry = torch.stack((
        active.float(), (rows.abs().square().sum(-1) > .5).sum(-1),
        energy(oracle), energy(full_sensitive), *(energy(wave) for wave in sensitive_errors),
        energy(original - oracle - sensitive_errors[0]), energy(adjusted - oracle - sensitive_errors[1]),
        cosine(original, oracle), cosine(adjusted, oracle),
        cosine(old_sensitive, full_sensitive), cosine(new_sensitive, full_sensitive),
    ), dim=-1)
    if not geometry.isfinite().all() or reader.training or any(p.requires_grad or p.grad is not None for p in reader.parameters()):
        raise ValueError('Margin diagnostic requires a finite frozen classifier')
    return decisions, errors, np.asarray(geometry.tolist(), dtype=np.float64)


def runtime_config(context, commit):
    rt = spectral_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs = project / 'runs'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_sensitive_oracle', run_root=str(runs / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[4],
              fixed_dose_parent=rt['spectral_checkpoint'], fixed_checkpoint=str(runs / R31_TRANSFER_RUNS[ARM]))
    rt['external_releases'].append(rt['fixed_checkpoint'])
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
                       label='R31_SENSITIVE_ORACLE', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='fixed_direction')


if __name__ == '__main__':
    main()

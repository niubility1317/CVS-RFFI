"""Separate correction direction, dose and spectral fusion on frozen LoRa source packets."""

import argparse
from functools import partial
import math
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .data import VIEWS
from .publish import release, release_commit
from .w24_observation_anchor_run import R31_TRANSFER_RUNS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_boundary_oracle import runtime_config as boundary_runtime
from .w24_r31_center_null_oracle import CONTROLS
from .w24_r31_direction_dose_oracle import predict_frozen
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_transfer
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure_oracle import match_dose


RUN = '20261209-diagnostic-lora-dura-r31-packet-spectral-fusion-s2026120773-r01'
ARM = 'native_packet_spectral_noise'
NATIVE_WEIGHT = .10
MODES = (
    *CONTROLS, 'spectral_parent', 'spectral_first', 'spectral_current',
    'spectral_prior', 'spectral_cleaned', 'spectral_equal_mix', 'spectral_chirp_oracle',
    'spectral_exact', 'spectral_dose_oracle', 'dose_current', 'dose_exact',
    'fusion_current', 'fusion_equal', 'fusion_oracle', 'fusion_exact',
)
DIAGNOSTICS = (
    'active_fraction', 'current_increment_rms', 'current_oracle_dose_fraction',
    'direction_match_retained_fraction', 'fusion_match_retained_fraction', 'oracle_measurement_fraction',
)


def scaled_increment(direction, fraction):
    chirps = direction.unflatten(-1, (-1, CHIRP_POINTS))
    return (chirps * fraction[..., None]).flatten(-2)


def optimal_fraction(aperture, direction, residual, *, chirpwise):
    """Bound a real line-search coefficient using W24 plus a small native IQ cost."""
    full = direction.unflatten(-1, (-1, CHIRP_POINTS))
    full_residual = residual.reshape_as(full)
    if not chirpwise:
        visible, wanted = (aperture.aperture(wave).flatten(1) for wave in (direction, residual))
        numerator = (visible.conj() * wanted).real.mean(-1, keepdim=True)
        numerator = numerator + NATIVE_WEIGHT * (direction.conj() * residual).real.mean(-1, keepdim=True)
        denominator = visible.abs().square().mean(-1, keepdim=True)
        denominator = denominator + NATIVE_WEIGHT * direction.abs().square().mean(-1, keepdim=True)
        return (numerator / denominator.clamp_min(1e-10)).clamp(0., 1.)

    # W24's recorded FIR reads adjacent chirp edges. Fit all columns jointly
    # against the actual aperture rather than dropping the cross-chirp terms.
    chirps = full.shape[-2]
    support = torch.eye(chirps, device=full.device, dtype=torch.bool)
    columns = (full[:, None] * support[..., None]).flatten(-2)
    visible = aperture.aperture(columns).flatten(-2)
    wanted = aperture.aperture(residual).flatten(1)
    native_weight = NATIVE_WEIGHT / chirps
    gram = (visible @ visible.mH).real / wanted.shape[-1]
    gram = gram + (native_weight * full.abs().square().mean(-1)).diag_embed()
    moment = (visible.conj() @ wanted.unsqueeze(-1)).squeeze(-1).real / wanted.shape[-1]
    moment = moment + native_weight * (full.conj() * full_residual).real.mean(-1)
    return box_least_squares(gram, moment)


def box_least_squares(gram, moment):
    """Preconditioned projected iterations for eight bounded real coefficients."""
    scale = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-10).sqrt()
    system = gram / (scale[..., None] * scale[:, None, :])
    bound = system.abs().sum(-1).amax(-1, keepdim=True).clamp_min(1.)
    drive = moment / scale
    value = torch.minimum(drive.clamp_min(0.), scale)
    accelerated = value
    for iteration in range(24):
        gradient = (system @ accelerated.unsqueeze(-1)).squeeze(-1) - drive
        step = torch.minimum((accelerated - gradient / bound).clamp_min(0.), scale)
        accelerated = step + iteration / (iteration + 3.) * (step - value)
        value = step
    return value / scale


def matched_increment(origin, edits):
    """Use feasible line segments out of one frozen endpoint to match actual native increments."""
    return tuple(origin + delta for delta in match_dose(tuple(edit - origin for edit in edits)))


def branch_endpoints(spectral, rollout, observed, base, old, radius, active):
    aligned = spectral.normalize(observed - rollout.reference, rollout.carrier, rollout.sigma)
    cleaned = aligned - rollout.noise[-1]
    proposals = (rollout.prior[-1], cleaned)
    scale = rollout.carrier * rollout.sigma
    return tuple(realize_edit(rollout.origin + (spectral.frame.synthesis(estimate) * scale).flatten(-2),
                              base, old, radius, active) for estimate in proposals)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, spectral):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    output = spectral.rollout(observed, anchor, base, old, radius, active)
    origin, (first, current) = output.origin, output.edits
    exact = realize_edit(reference / scale - base, base, old, radius, active)
    prior, cleaned = branch_endpoints(spectral, output, observed, base, old, radius, active)
    contrast = cleaned - prior
    aperture = parent.aperture
    share = optimal_fraction(aperture, contrast, exact - prior, chirpwise=True)
    fused = realize_edit(prior + scaled_increment(contrast, share), base, old, radius, active)
    balanced = (prior + cleaned) * .5
    direction = current - origin
    best_dose = optimal_fraction(aperture, direction, exact - origin, chirpwise=False)
    dose_fit = origin + scaled_increment(direction, best_dose)
    dose_matched = matched_increment(origin, (current, exact))
    fusion_matched = matched_increment(origin, (current, balanced, fused, exact))
    edits = (origin, first, current, prior, cleaned, balanced, fused, exact, dose_fit, *dose_matched, *fusion_matched)
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed) for edit in edits))
    doses = [torch.stack(tuple(packet_norm(edit - origin) for edit in group))
             for group in (dose_matched, fusion_matched)]
    if (not excess.isfinite().all() or (excess > 2e-5).any()
            or any((value.amax(0) - value.amin(0) > 2e-5).any() for value in doses)):
        raise ValueError('Spectral diagnostic broke the shared native budget or matched increments')
    points = (anchor, *controls[-3:], *(base + edit for edit in edits))
    decisions, errors = classify_edits(reader, raw, reference, active, scale, points, MODES)
    magnitude = packet_norm(direction)
    ratios = tuple(value[0] / magnitude.clamp_min(1e-10) for value in doses)
    stats = torch.stack((active.float(), magnitude / math.sqrt(direction.shape[-1]),
                         best_dose[:, 0], *ratios, share.mean(-1)), dim=-1)
    return decisions, errors, np.asarray(stats.tolist(), dtype=np.float32)


def runtime_config(context, commit):
    rt = boundary_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    run_root = project / 'runs'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_packet_spectral_oracle', run_root=str(run_root / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[4],
              spectral_checkpoint=str(run_root / R31_TRANSFER_RUNS[ARM]))
    rt['external_releases'].append(rt['spectral_checkpoint'])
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
        fit_runtime = dict(rt, run_root=rt['spectral_checkpoint'], r31_native_transfer=ARM)
        spectral = frozen_transfer(fit_runtime, contract).head
        predict_frozen(rt, partial(evaluate, spectral=spectral), VIEWS, CONTROLS, MODES, native_evidence=False,
                       label='R31_SPECTRAL_FUSION_ORACLE', diagnostic_metrics=DIAGNOSTICS)
    else:
        score(rt, scenes=VIEWS, modes=MODES, reference='spectral_parent')


if __name__ == '__main__':
    main()

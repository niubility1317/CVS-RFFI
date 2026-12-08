"""Test where independent local gains add source-only LoRa correction capacity."""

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
from .w24_observation_residual import CHIRP_POINTS, chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE
from .w24_r31_complex_span import chirp_columns, correction_atoms, fit_direction, runtime_config as span_runtime
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_joint import EDGE_SPAN
from .w24_r31_joint_oracle import frozen_joint
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure_oracle import match_dose


RUN = '20261209-diagnostic-lora-dura-r31-joint-complex-regions-s2026120773-r01'
MODES = (*CONTROLS, 'joint_current', 'joint_chirp_lag', 'joint_halves', 'joint_edge_interior', 'joint_exact_full',
         'matched_current', 'matched_uniform', 'matched_halves', 'matched_edges', 'matched_exact_full')


def partition_columns(atoms, base, mask):
    split = (atoms[:, :, None] * torch.stack((mask, ~mask))[None, None, :, None]).flatten(1, 2)
    packed = split.flatten(-2)
    allowed = chirp_shape(packed, base[:, None].expand_as(packed)).unflatten(-1, atoms.shape[-2:])
    return chirp_columns(allowed)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, joint):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    frozen = joint.details(observed, anchor, base, old, radius, active)
    exact = realize_edit(reference / scale - base, base, old, radius, active)
    residual = exact - frozen.edit
    atoms = correction_atoms(frozen, base)
    position = torch.arange(CHIRP_POINTS, device=base.device)
    halves = position < CHIRP_POINTS // 2
    edge = (position < EDGE_SPAN) | (position >= CHIRP_POINTS - EDGE_SPAN)
    fits = [fit_direction(parent.aperture, chirp_columns(atoms), residual)]
    for region in (halves, edge):
        fits.append(fit_direction(parent.aperture, partition_columns(atoms, base, region), residual))
    realized = tuple(realize_edit(frozen.edit + fit, base, old, radius, active) for fit in fits)
    edits = (frozen.edit, *realized, exact)
    matched = match_dose(edits)
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                               for edit in (*edits, *matched)))
    dose = torch.stack(tuple(packet_norm(edit) for edit in matched))
    if not excess.isfinite().all() or (excess > 2e-5).any() or (dose.amax(0) - dose.amin(0) > 2e-5).any():
        raise ValueError('Regional complex span did not hold the native constraint or actual dose')
    points = (anchor, *controls[-3:], *(base + edit for edit in (*edits, *matched)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_complex_regions', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[1, 7])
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
        joint = frozen_joint(Path(rt['joint_checkpoint']), contract)
        predict_frozen(rt, partial(evaluate, joint=joint), SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_COMPLEX_REGIONS')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

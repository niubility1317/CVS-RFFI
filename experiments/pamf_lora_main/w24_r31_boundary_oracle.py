"""Measure source-only gain from estimating the two LoRa chirp boundaries separately."""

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
from .w24_observation_anchor_run import R31_TRANSFER_RUNS, source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS, chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE
from .w24_r31_complex_regions import runtime_config as regional_runtime
from .w24_r31_complex_span import chirp_columns, correction_atoms, fit_direction
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_joint import EDGE_SPAN
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_regional_head
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure_oracle import match_dose


RUN = '20261209-diagnostic-lora-dura-r31-boundary-complex-span-s2026120773-r01'
MODES = (*CONTROLS, 'regional_current', 'regional_shared_ends', 'regional_split_middle', 'regional_split_ends',
         'regional_exact_full', 'matched_regional', 'matched_shared_ends', 'matched_split_middle',
         'matched_split_ends', 'matched_exact_full')


def boundary_masks(device):
    position = torch.arange(CHIRP_POINTS, device=device)
    start = position < EDGE_SPAN
    end = position >= CHIRP_POINTS - EDGE_SPAN
    middle = ~(start | end)
    early = position < CHIRP_POINTS // 2
    return (torch.stack((start | end, middle)),
            torch.stack((start | end, middle & early, middle & ~early)),
            torch.stack((start, middle, end)))


def projected_columns(atoms, base, masks):
    parts = (atoms[:, :, None] * masks[None, None, :, None, :]).flatten(1, 2)
    packed = parts.flatten(-2)
    feasible = chirp_shape(packed, base[:, None].expand_as(packed)).unflatten(-1, atoms.shape[-2:])
    return chirp_columns(feasible)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, regional):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    controls = parent(*terms)
    base = controls[-2]
    old, radius = native_budget(base, anchor, removed)
    args = (observed, anchor, base, old, radius, active)
    current = regional(*args)
    exact = realize_edit(reference / scale - base, base, old, radius, active)
    atoms = correction_atoms(regional.baseline.details(*args), base)
    residual = exact - current
    fits = (fit_direction(parent.aperture, projected_columns(atoms, base, masks), residual)
            for masks in boundary_masks(base.device))
    edits = (current, *(realize_edit(current + fit, base, old, radius, active) for fit in fits), exact)
    matched = match_dose(edits)
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                               for edit in (*edits, *matched)))
    dose = torch.stack(tuple(packet_norm(edit) for edit in matched))
    if not excess.isfinite().all() or (excess > 2e-5).any() or (dose.amax(0) - dose.amin(0) > 2e-5).any():
        raise ValueError('The boundary capacity comparison violated the original budget or matched dose')
    points = (anchor, *controls[-3:], *(base + edit for edit in (*edits, *matched)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = regional_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_boundary_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[1, 7],
              boundary_parent_root=str(project / 'runs' / R31_TRANSFER_RUNS['native_regional_direction']),
              local_direction_parent=rt['joint_checkpoint'], edge_parent_root=rt['direction_dose_root'])
    rt['external_releases'].append(rt['boundary_parent_root'])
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
        regional = frozen_regional_head(rt, contract)
        predict_frozen(rt, partial(evaluate, regional=regional), SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_BOUNDARY_SPAN')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

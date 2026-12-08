"""Source-only capacity test for signed, local complex corrections to a frozen joint prior."""

import argparse
from functools import partial
import math
from pathlib import Path, PurePosixPath

import torch
from torch.nn import functional as F

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import source_contract
from .w24_observation_context_audit import score
from .w24_observation_residual import chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_joint import BAND_WIDTHS, coefficient_tiles, signal_tiles
from .w24_r31_joint_oracle import frozen_joint, runtime_config as fusion_runtime
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure_oracle import match_dose


RUN = '20261209-diagnostic-lora-dura-r31-joint-complex-span-s2026120773-r01'
MODES = (*CONTROLS, 'joint_current', 'joint_packet_phase', 'joint_chirp_phase', 'joint_chirp_lag',
         'joint_exact_full', 'matched_current', 'matched_chirp_lag', 'matched_exact_full')
NATIVE_WEIGHT = .10
RIDGE = .015


def innovation_fields(wave):
    # Each zero-padded shift is confined to its own chirp.
    return wave, wave.conj(), F.pad(wave[..., 1:], (0, 1)), F.pad(wave[..., :-1], (1, 0))


def band_masks(wave):
    count = torch.tensor(BAND_WIDTHS, device=wave.device)
    return torch.eye(len(BAND_WIDTHS), device=wave.device, dtype=torch.bool).repeat_interleave(count, dim=-1)


def correction_atoms(result, base):
    innovation = signal_tiles(result.observed - result.prior)
    fields = torch.stack(innovation_fields(innovation), dim=1)
    tiles = coefficient_tiles(fields)
    masks = band_masks(innovation)[None, None, :, None, None, :]
    bands = signal_tiles(tiles[:, :, None] * masks)
    physical = bands * (result.frame * result.sigma)[:, None, None]
    atoms = physical.flatten(1, 2).flatten(-2)
    return chirp_shape(atoms, base[:, None].expand_as(atoms)).unflatten(-1, innovation.shape[-2:])


def chirp_columns(atoms):
    chirps = atoms.shape[-2]
    support = torch.eye(chirps, device=atoms.device, dtype=torch.bool)
    return (atoms[:, :, None] * support[None, None, :, :, None]).flatten(1, 2).flatten(-2)


def fit_direction(aperture, atoms, target):
    """Fit a complex ridge with mean W24 error and a small native fidelity term."""
    visible = torch.cat(tuple(aperture.aperture(group).flatten(2) for group in atoms.split(12, dim=1)), dim=1)
    reference = aperture.aperture(target).flatten(1)
    native_scale = math.sqrt(NATIVE_WEIGHT / target.shape[-1])
    visible_scale = 1. / math.sqrt(reference.shape[-1])
    basis = torch.cat((visible * visible_scale, atoms * native_scale), dim=-1)
    desired = torch.cat((reference * visible_scale, target * native_scale), dim=-1)
    lengths = basis.norm(dim=-1, keepdim=True).clamp_min(1e-8)
    basis = (basis / lengths).transpose(1, 2)
    gram = basis.mH @ basis
    gram.diagonal(dim1=-2, dim2=-1).add_(RIDGE)
    weights = torch.linalg.solve(gram, basis.mH @ desired.unsqueeze(-1))
    return ((weights / lengths) * atoms).sum(dim=1)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference, *, joint):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    control = parent(*terms)
    base = control[-2]
    old, radius = native_budget(base, anchor, removed)
    result = joint.details(observed, anchor, base, old, radius, active)
    full = realize_edit(reference / scale - base, base, old, radius, active)
    atoms = correction_atoms(result, base)
    packet = atoms[:, :len(BAND_WIDTHS)]
    spaces = (packet.flatten(-2), chirp_columns(packet), chirp_columns(atoms))
    residual = full - result.edit
    fitted = tuple(fit_direction(parent.aperture, space, residual) for space in spaces)
    edits = (result.edit, *(realize_edit(result.edit + value, base, old, radius, active) for value in fitted), full)
    matched = match_dose((edits[0], edits[-2], full))
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                               for edit in (*edits, *matched)))
    doses = torch.stack(tuple(packet_norm(edit) for edit in matched))
    if not excess.isfinite().all() or (excess > 2e-5).any() or (doses.amax(0) - doses.amin(0) > 2e-5).any():
        raise ValueError('Complex span diagnostic broke the shared budget or matched dose')
    points = (anchor, *control[-3:], *(base + edit for edit in (*edits, *matched)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = fusion_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_complex_span', run_root=str(project / 'runs' / RUN),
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
        learner = frozen_joint(Path(rt['joint_checkpoint']), contract)
        predict_frozen(rt, partial(evaluate, joint=learner), SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_COMPLEX_SPAN')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

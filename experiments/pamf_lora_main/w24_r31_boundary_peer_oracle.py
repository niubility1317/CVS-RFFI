"""Compare adjacent versus local boundary information at matched source-only capacity."""

import argparse
from functools import partial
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
from .w24_observation_residual import CHIRP_POINTS, chirp_shape
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_boundary_oracle import boundary_masks, projected_columns, runtime_config as boundary_runtime
from .w24_r31_boundary_transfer import adjacent_edges, oriented_edges
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE
from .w24_r31_complex_span import chirp_columns, correction_atoms, fit_direction
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_joint import EDGE_SPAN
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_native_transfer_fit import frozen_regional_head
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure_oracle import match_dose


RUN = '20261209-diagnostic-lora-dura-r31-boundary-adjacent-span-s2026120773-r01'
MODES = (*CONTROLS, 'regional_current', 'shared_atoms', 'extra_local', 'extra_adjacent', 'regional_exact_full',
         'matched_regional', 'matched_shared', 'matched_local', 'matched_adjacent', 'matched_exact_full')


def per_edge_columns(fields, frame, base):
    values = torch.stack(fields, dim=1)[..., :EDGE_SPAN]
    chirp = torch.arange(values.shape[2], device=values.device)
    valid = torch.stack((chirp > 0, chirp + 1 < len(chirp)), dim=-1)
    left, right = (values * valid[None, None, :, :, None]).unbind(dim=3)
    left = F.pad(left, (0, CHIRP_POINTS - EDGE_SPAN))
    right = F.pad(right.flip(-1), (CHIRP_POINTS - EDGE_SPAN, 0))
    packed = (torch.stack((left, right), dim=2) * frame[:, None, None]).flatten(1, 2).flatten(-2)
    projected = chirp_shape(packed, base[:, None].expand_as(packed)).unflatten(-1, frame.shape[-2:])
    return chirp_columns(projected)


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
    state = regional.baseline.details(*args)
    atoms = projected_columns(correction_atoms(state, base), base, boundary_masks(base.device)[-1])
    error = (observed - base - current).unflatten(-1, (-1, CHIRP_POINTS)) * state.frame.conj() / state.sigma
    edges = oriented_edges(error)
    peer = adjacent_edges(edges)
    local = (F.pad(edges[..., 2:], (0, 2)), F.pad(edges[..., :-2], (2, 0)))
    extra = (local, (peer, peer.conj()))
    residual = exact - current
    fits = [fit_direction(parent.aperture, atoms, residual)]
    for fields in extra:
        columns = torch.cat((atoms, per_edge_columns(fields, state.frame * state.sigma, base)), dim=1)
        fits.append(fit_direction(parent.aperture, columns, residual))
    edits = (current, *(realize_edit(current + fit, base, old, radius, active) for fit in fits), exact)
    matched = match_dose(edits)
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                               for edit in (*edits, *matched)))
    dose = torch.stack(tuple(packet_norm(edit) for edit in matched))
    if not excess.isfinite().all() or (excess > 2e-5).any() or (dose.amax(0) - dose.amin(0) > 2e-5).any():
        raise ValueError('Boundary evidence comparison changed the native budget or matched dose')
    points = (anchor, *controls[-3:], *(base + edit for edit in (*edits, *matched)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = boundary_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_boundary_peer_oracle', run_root=str(project / 'runs' / RUN),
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
        regional = frozen_regional_head(rt, contract)
        predict_frozen(rt, partial(evaluate, regional=regional), SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_BOUNDARY_PEER_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

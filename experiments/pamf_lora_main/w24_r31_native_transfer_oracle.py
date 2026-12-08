"""Probe exact source-only coefficients for the measured native IQ proposals."""

import argparse
from functools import lru_cache
from pathlib import Path, PurePosixPath

import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE, match_increment, runtime_config as edge_runtime
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_native_transfer import NativeTransfer, native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms


RUN = '20261208-diagnostic-lora-dura-r31-native-transfer-span-s2026120773-r01'
MODES = (*CONTROLS, 'exact_native_local', 'exact_native_peer', 'matched_native_local',
         'matched_native_peer', 'exact_native_budget')
TILE = 64
RIDGE = .04


def bounded_coefficients(gram, moment):
    """Solve the complex quadratic under separate in-phase and quadrature boxes."""
    real, imag = gram.real, gram.imag
    hessian = torch.cat((torch.cat((real, -imag), dim=-1), torch.cat((imag, real), dim=-1)), dim=-2)
    force = torch.cat((moment.real, moment.imag), dim=-1).unsqueeze(-1)
    step = hessian.abs().sum(-1).amax(-1)[..., None, None].clamp_min(1e-12).reciprocal()
    # Use the row-sum spectral bound for a stable projected step in every tile.
    scaled, drive = step * hessian, step * force
    projection = torch.zeros_like(drive)
    accelerated = projection
    for iteration in range(96):
        next_projection = (accelerated - scaled @ accelerated + drive).clamp(-1., 1.)
        accelerated = next_projection + iteration / (iteration + 3.) * (next_projection - projection)
        projection = next_projection
    in_phase, quadrature = projection.squeeze(-1).chunk(2, dim=-1)
    return torch.complex(in_phase, quadrature)


@lru_cache(maxsize=1)
def encoder(device):
    return NativeTransfer(with_peer=True).to(device).eval()


def tile_transfer(proposals, target):
    """Fit one bounded complex gain per proposal per disjoint native tile."""
    bases = proposals.unflatten(-1, (-1, TILE)).transpose(2, 3)
    response = target.unflatten(-1, (-1, TILE))
    gram = bases.conj() @ bases.transpose(-1, -2)
    diagonal = gram.diagonal(dim1=-2, dim2=-1).real
    ridge = RIDGE * diagonal.mean(-1, keepdim=True).clamp_min(1e-5)
    identity = torch.eye(bases.shape[-2], device=bases.device, dtype=bases.dtype)
    moment = (bases.conj() @ response.unsqueeze(-1)).squeeze(-1)
    weights = bounded_coefficients(gram + ridge[..., None] * identity, moment)
    return (weights[..., None] * bases).sum(-2).flatten(-2)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    outputs = parent(*terms)
    base = outputs[-2]
    exact = reference / scale - base
    transform = encoder(base.device)
    proposals, _, _ = transform.innovations(observed, anchor, base)
    limited = proposals[:, :, :-1]
    target = exact.unflatten(-1, (-1, len(transform.chirp))) * transform.chirp.conj()
    old, radius = native_budget(base, anchor, removed)
    corrections = tuple((tile_transfer(basis, target) * transform.chirp).flatten(-2) for basis in (limited, proposals))
    edits = tuple(realize_edit(edit, base, old, radius, active) for edit in corrections)
    upper = realize_edit(exact, base, old, radius, active)
    points = (anchor, *outputs[-3:], *(base + edit for edit in (*edits, *match_increment(*edits), upper)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = edge_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_native_transfer_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[0, 4, 7])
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_NATIVE_TRANSFER_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

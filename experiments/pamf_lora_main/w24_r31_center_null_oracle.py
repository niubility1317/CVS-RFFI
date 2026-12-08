"""Measure the source-only accuracy ceiling of center-protected LoRa edge edits."""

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
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_edge_context import EdgeGeometry, packet, windows
from .w24_r31_private_innovation_bands import CONTROLS, runtime_config as band_runtime
from .w24_r31_residual_split_fit import r31_terms


RUN = '20261208-diagnostic-lora-dura-r31-center-null-edge-s2026120773-r01'
REFERENCE = 'r31_redraw_single'
MODES = (*CONTROLS, 'exact_center_null', 'exact_direct_edges', 'matched_center_null', 'matched_direct_edges')


@lru_cache(maxsize=1)
def edge_geometries(aperture):
    device = aperture.indices.device
    return (EdgeGeometry(aperture).to(device), EdgeGeometry(aperture, preserve_center=False).to(device))


def match_increment(one, two):
    lengths = tuple(edit.norm(dim=-1, keepdim=True) for edit in (one, two))
    target = torch.minimum(*lengths)
    return tuple(edit * (target / norm.clamp_min(1e-12)) for edit, norm in zip((one, two), lengths, strict=True))


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    outputs = parent(*terms)
    base = outputs[-2]
    target = windows(reference / scale - base)
    edits = []
    for geometry in edge_geometries(parent.aperture):
        _, _, _, *limits = geometry.inputs(terms, base)
        edits.append(packet(geometry.apply(geometry.encode(target), *limits)))
    exact_edits = (*edits, *match_increment(*edits))
    for index, edit in enumerate(exact_edits):
        repaired = base + edit
        excess = (repaired - terms[2]).norm(dim=-1) - .5 * terms[3].norm(dim=-1)
        if (excess > 2e-5).any() or not excess.isfinite().all():
            raise ValueError('Exact edge diagnostic exceeds the common native budget')
        if index % 2 == 0:
            center_change = (edit[..., parent.aperture.indices] * parent.aperture.taps).sum(-1)
            if center_change.abs().max() > 2e-6:
                raise ValueError('Center-protected oracle changed the center observation')
    points = (terms[2], *outputs[-3:], *(base + edit for edit in exact_edits))
    return classify_edits(reader, raw, reference, terms[-1], scale, points, MODES)


def runtime_config(context, commit):
    rt = band_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_center_null_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[6, 7, 4], fixed_noise_redraw=False)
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_CENTER_NULL_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

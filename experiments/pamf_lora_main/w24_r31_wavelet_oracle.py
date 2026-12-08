"""Attribute the exact correction across three native scales on source V only."""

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
from .w24_observation_residual import CHIRP_POINTS, nominal_chirp
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm, scale_packet
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_center_null_oracle import CONTROLS, REFERENCE, runtime_config as edge_runtime
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_native_transfer import native_budget, realize_edit
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_structure_oracle import match_dose
from .w24_r31_wavelet import carrier_frame, haar_analysis, haar_synthesis


RUN = '20261209-diagnostic-lora-dura-r31-native-wavelet-oracle-s2026120773-r01'
BANDS = ('fine', 'middle', 'coarse')
MODES = (*CONTROLS, *(f'exact_{band}' for band in BANDS), *(f'matched_{band}' for band in BANDS),
         'matched_wavelet_full', 'exact_wavelet_full')


def scale_directions(exact, frame):
    aligned = exact.unflatten(-1, (-1, CHIRP_POINTS)) * frame.conj()
    coarse, details = haar_analysis(aligned)
    zeros = tuple(torch.zeros_like(detail) for detail in details)
    fine = haar_synthesis(torch.zeros_like(coarse), (*details[:2], *zeros[2:]))
    middle = haar_synthesis(torch.zeros_like(coarse), (*zeros[:2], *details[2:4], zeros[4]))
    slow = haar_synthesis(coarse, (*zeros[:4], details[4]))
    return tuple((wave * frame).flatten(-2) for wave in (fine, middle, slow))


@lru_cache(maxsize=1)
def carrier_reference(device):
    return nominal_chirp().to(device)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, parent, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    observed, _, anchor, removed, active = terms
    outputs = parent(*terms)
    base = outputs[-2]
    old, radius = native_budget(base, anchor, removed)
    full = realize_edit(reference / scale - base, base, old, radius, active)
    frame, _ = carrier_frame(observed, base, carrier_reference(base.device))
    bands = scale_directions(full, frame)
    native = tuple(realize_edit(band, base, old, radius, active) for band in bands)
    dose = packet_norm(full)
    proposals = tuple(scale_packet(band, dose / packet_norm(band).clamp_min(1e-12)) for band in bands)
    clipped = tuple(realize_edit(band, base, old, radius, active) for band in proposals)
    matched = match_dose((*clipped, full))
    excess = torch.stack(tuple(packet_norm(base + edit - anchor) - .5 * packet_norm(removed)
                               for edit in (*native, *matched, full)))
    matched_norms = torch.stack(tuple(packet_norm(edit) for edit in matched))
    if (not excess.isfinite().all() or (excess > 2e-5).any()
            or (matched_norms.amax(0) - matched_norms.amin(0) > 2e-5).any()):
        raise ValueError('Wavelet oracle projection broke the shared budget or matched dose')
    points = (anchor, *outputs[-3:], *(base + edit for edit in (*native, *matched, full)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = edge_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_wavelet_oracle', run_root=str(project / 'runs' / RUN),
              release_root=str(project / 'releases' / f'{RUN}-release'), allowed_gpus=[4, 3], gpu_min_free_mib=6144)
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_WAVELET_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=REFERENCE)


if __name__ == '__main__':
    main()

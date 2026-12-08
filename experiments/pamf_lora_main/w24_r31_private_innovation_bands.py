"""Localize the missed stochastic private direction in LoRa W24."""

import argparse
from pathlib import Path, PurePosixPath

import torch
from torch.nn import functional as F

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, R31_PAIRED_PRIVATE_MODES, R31_PAIRED_PRIVATE_RUN, TRAIN_RUN
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import CENTER, W24
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_private_redraw_oracle import draw_observations, measure_errors, normalize_or_replay, project_request
from .w24_r31_risk_span import runtime_config as span_runtime


RUN = '20261208-diagnostic-lora-dura-r31-private-innovation-bands-s2026120773-r01'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, 'r31_window_risk_mix', *R31_PAIRED_PRIVATE_MODES)
BANDS = ('center', 'edges', 'center_low', 'center_high')
MODES = (*CONTROLS, 'matched_learned', 'matched_innovation', *(f'matched_innovation_{band}' for band in BANDS))
LOW_BIN = 32


def partition_innovation(innovation, axis):
    center = innovation[..., :CENTER]
    frame = axis[..., :CENTER]
    aligned = center * frame.conj()
    spectrum = torch.fft.fft(aligned, norm='ortho')
    bins = torch.arange(CENTER, device=innovation.device)
    low_bins = torch.minimum(bins, CENTER - bins) <= LOW_BIN
    slow = torch.fft.ifft(spectrum * low_bins, norm='ortho') * frame
    center_only = F.pad(center, (0, W24 - CENTER))
    center_low = F.pad(slow, (0, W24 - CENTER))
    return center_only, innovation - center_only, center_low, center_only - center_low


@torch.no_grad()
def evaluate(head, dura, reader, threshold, learned, raw, reference, *draws):
    aperture = learned.aperture
    bundle = measure_errors(head, dura, threshold, learned, raw, reference, draws, 'redraw_pair')
    terms, scale, inputs, outputs, original, estimate, _, _, innovation = bundle
    start, _, active = terms[2:]
    matched = normalize_or_replay(project_request(aperture, inputs, estimate), original)
    proposals = (innovation, *partition_innovation(innovation, inputs[1]))
    edits = tuple(normalize_or_replay(project_request(aperture, inputs, estimate + change), matched)
                  for change in proposals)
    points = (start, outputs[-3], *outputs[-2:], start + matched, *(start + edit for edit in edits))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_private_innovation_bands', run_root=str(runs / RUN),
              release_root=str(releases / f'{RUN}-release'), direction_dose_root=str(runs / R31_PAIRED_PRIVATE_RUN),
              training_release_root=str(releases / f'{TRAIN_RUN}-release'), allowed_gpus=[7, 6, 1],
              fixed_noise_redraw=True, r31_packet_direction=True, r31_native_budget=True,
              r31_split_direction=True, r31_paired_private=True)
    rt['external_releases'].extend(rt[key] for key in ('direction_dose_root', 'training_release_root'))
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False,
                       label='R31_PRIVATE_INNOVATION_BANDS', case_generator=draw_observations)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='matched_learned')


if __name__ == '__main__':
    main()

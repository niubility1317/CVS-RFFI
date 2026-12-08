"""Diagnose stable and observation-specific errors within the private W24 direction."""

import argparse
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_factor_audit import trace_components
from .w24_observation_anchor_run import R31_NATIVE_BUDGET_RUN, TRAIN_RUN
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm, restrict, scale_packet
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_coherent_direction_oracle import (
    CONTROLS as PARENT_CONTROLS, RUN as COHERENT_RUN, match_actual_dose, phase_aligned_replacements,
)
from .w24_r31_direction_dose_fit import example
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_private_direction import chirp_components
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_risk_span import runtime_config as span_runtime


RUN = '20261208-diagnostic-lora-dura-r31-private-redraw-s2026120773-r01'
DRAWS = 6
CONTROLS = (*PARENT_CONTROLS, 'matched_learned', 'matched_private_exact')
MODES = (*CONTROLS, 'matched_private_stable', 'matched_private_innovation')


def draw_observations(namespace, scene, packet):
    physical, receiver, original = packet
    if scene == 'clean':
        return original, original
    received, exact, _, *replicates = trace_components(original, scene, receiver, physical, namespace, redraw=DRAWS)
    return received, exact.astype(np.complex64), *replicates


def private_errors(primary, redraws, axis):
    stable = torch.stack(redraws).mean(0) if redraws else primary
    _, stable_private = chirp_components(stable * axis.conj())
    _, innovation_private = chirp_components((primary - stable) * axis.conj())
    return stable_private * axis, innovation_private * axis


def project_request(aperture, inputs, wave):
    return aperture(restrict(wave, inputs[5], wave.norm(dim=-1, keepdim=True), inputs[4]))


def normalize_or_replay(request, matched):
    norm = packet_norm(request)
    scaled = scale_packet(request, packet_norm(matched) / norm.clamp_min(1e-10))
    return torch.where(norm[:, None] > 1e-10, scaled, matched)


@torch.no_grad()
def measure_errors(head, dura, threshold, learned, raw, reference, draws, arm):
    aperture = learned.aperture
    predictor = learned.heads[arm]

    def source_state(observed):
        terms, scale = r31_terms(dura, head, threshold, observed)
        inputs, _, removed, _, teacher = example(aperture, learned.parent, terms, reference / scale,
                                                 start_at_r31=True, pooled=True)
        return terms, scale, inputs, removed, teacher

    terms, scale, inputs, _, teacher = source_state(raw)
    start = terms[2]
    outputs = learned(*terms)
    index = list(learned.heads).index(arm) - len(learned.heads)
    original = outputs[index] - start
    estimated, wanted = (aperture.aperture(edit) for edit in (original, teacher))
    redraws = []
    for draw in draws:
        redrawn, draw_scale, draw_inputs, removed, draw_teacher = source_state(draw)
        edit = predictor(aperture, draw_inputs, removed)[0]
        realized_edit = (redrawn[2] + edit) - redrawn[2]
        # The simulator fixes AGC. Undo each restoration's internal normalization before averaging.
        redraws.append(aperture.aperture(draw_teacher - realized_edit) * (draw_scale / scale)[..., None])
    stable, innovation = private_errors(wanted - estimated, redraws, inputs[1])
    return terms, scale, inputs, outputs, original, estimated, wanted, stable, innovation


@torch.no_grad()
def evaluate(head, dura, reader, threshold, learned, raw, reference, *draws):
    aperture = learned.aperture
    bundle = measure_errors(head, dura, threshold, learned, raw, reference, draws, 'native_budget_local')
    terms, scale, inputs, outputs, original, estimated, wanted, stable, innovation = bundle
    start, _, active = terms[2:]
    requests = phase_aligned_replacements(estimated, wanted, inputs[1])
    proposals = tuple(project_request(aperture, inputs, wave) for wave in requests)
    replay, _, full_private, _ = match_actual_dose(proposals, original)
    stable_edit, innovation_edit = (normalize_or_replay(project_request(aperture, inputs, estimated + delta), replay)
                                    for delta in (stable, innovation))
    points = (start, outputs[-3], *outputs[-2:], *(start + edit for edit in (replay, full_private, stable_edit, innovation_edit)))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_private_redraw_oracle', run_root=str(runs / RUN),
              release_root=str(releases / f'{RUN}-release'), direction_dose_root=str(runs / R31_NATIVE_BUDGET_RUN),
              source_controls_root=str(runs / COHERENT_RUN), fixed_noise_redraw=True,
              training_release_root=str(releases / f'{TRAIN_RUN}-release'), allowed_gpus=[3, 6, 1],
              r31_packet_direction=True, r31_native_budget=True)
    rt['external_releases'].extend(rt[key] for key in ('direction_dose_root', 'training_release_root', 'source_controls_root'))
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_PRIVATE_REDRAW_ORACLE',
                       case_generator=draw_observations, control_views=SCENES)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='matched_learned')


if __name__ == '__main__':
    main()

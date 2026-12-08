"""Source-only common/private W24 direction replacements at fixed native dose."""

import argparse
from pathlib import Path, PurePosixPath

import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read
from .publish import release, release_commit
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, R31_NATIVE_BUDGET_MODES, R31_NATIVE_BUDGET_RUN, TRAIN_RUN
from .w24_observation_context_audit import score
from .w24_observation_residual_source import dispatch
from .w24_r31_aperture_complement import packet_norm, restrict, scale_packet
from .w24_r31_aperture_oracle import classify_edits
from .w24_r31_direction_dose_fit import example
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_risk_span import runtime_config as span_runtime


RUN = '20261208-diagnostic-lora-dura-r31-coherent-direction-s2026120773-r01'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, 'r31_window_risk_mix', *R31_NATIVE_BUDGET_MODES)
MODES = (*CONTROLS, 'matched_learned', 'matched_common_exact', 'matched_private_exact', 'matched_full_exact')


def phase_aligned_replacements(estimate, desired, axis):
    estimated = estimate * axis.conj()
    expected = desired * axis.conj()
    change = expected - estimated
    common = change.mean(1, keepdim=True)
    return estimate, (estimated + common) * axis, (expected - common) * axis, desired


def match_actual_dose(proposals, original):
    norms = torch.stack([packet_norm(edit) for edit in proposals])
    valid = (norms > 1e-10).all(0)
    common = packet_norm(original) * valid
    return tuple(scale_packet(edit, common / norm.clamp_min(1e-10))
                 for edit, norm in zip(proposals, norms, strict=True))


@torch.no_grad()
def evaluate(head, dura, reader, threshold, learned, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    start, removed, active = terms[2:]
    inputs, _, _, _, teacher = example(learned.aperture, learned.parent, terms, reference / scale,
                                      start_at_r31=True, pooled=True)
    outputs = learned(*terms)
    original = outputs[-2] - start
    actual, exact = (learned.aperture.aperture(edit) for edit in (original, teacher))
    requests = phase_aligned_replacements(actual, exact, inputs[1])
    proposals = tuple(learned.aperture(restrict(edit, inputs[5], edit.norm(dim=-1, keepdim=True), active))
                      for edit in requests)
    variants = match_actual_dose(proposals, original)
    points = (start, outputs[-3], *outputs[-2:], *(start + edit for edit in variants))
    return classify_edits(reader, raw, reference, active, scale, points, MODES)


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_coherent_direction_oracle', run_root=str(runs / RUN),
              release_root=str(releases / f'{RUN}-release'), direction_dose_root=str(runs / R31_NATIVE_BUDGET_RUN),
              training_release_root=str(releases / f'{TRAIN_RUN}-release'), allowed_gpus=[7, 6, 1],
              r31_packet_direction=True, r31_native_budget=True)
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_COHERENT_DIRECTION_ORACLE')
    else:
        score(rt, scenes=SCENES, modes=MODES, reference='matched_learned')


if __name__ == '__main__':
    main()

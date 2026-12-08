"""Source-only phase counterfactuals for a frozen W24 native-evidence head."""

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
from .w24_observation_anchor_run import PHASE_ANCHOR_MODE, R31_NATIVE_EVIDENCE_MODES, R31_NATIVE_EVIDENCE_RUN, TRAIN_RUN
from .w24_observation_aperture_audit import native_aperture, native_numpy, readout
from .w24_observation_context_audit import score
from .w24_observation_residual import CHIRP_POINTS, keep_low_noise
from .w24_observation_residual_source import dispatch
from .w24_r31_direction_dose_fit import direction_inputs, scale_chirps
from .w24_r31_direction_dose_oracle import SCENES, predict_frozen
from .w24_r31_native_evidence import SIGNED_CHANNELS, inputs_for_arm
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_risk_span import runtime_config as span_runtime


RUN = '20261208-diagnostic-lora-dura-r31-native-phase-s2026120773-r01'
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, 'r31_window_risk_mix', *R31_NATIVE_EVIDENCE_MODES)
MODES = (*CONTROLS, 'native_matched_phase', 'native_exact_phase', 'native_noise_phase', 'native_reversed_phase')
LABEL = 'R31_NATIVE_PHASE_ORACLE'


def transplant_phase(observed, desired):
    requested_power = desired.abs()
    phase = desired / requested_power.clamp_min(1e-8)
    return torch.where(requested_power > 1e-8, observed.abs() * phase, observed)


def replace_phase(inputs, signed):
    features, *context = inputs
    return (torch.cat((features[:, :, :-SIGNED_CHANNELS], signed), dim=2), *context)


def match_chirp_dose(learned_edit, directions):
    def modulus(value):
        return value.unflatten(-1, (-1, CHIRP_POINTS)).to(torch.complex128).norm(dim=-1)

    native_norms = [modulus(direction) for direction in directions]
    common = torch.stack([modulus(learned_edit), *native_norms]).amin(0)
    return tuple(scale_chirps(direction, (common / norm.clamp_min(torch.finfo(norm.dtype).tiny)).to(direction.real.dtype))
                 for direction, norm in zip(directions, native_norms, strict=True))


@torch.no_grad()
def phase_alternatives(evidence, received, exact, anchor, inputs):
    sigma = inputs[2][..., None]
    positions = evidence.samples
    observed = evidence.invisible(received)[:, positions] / sigma
    signal = evidence.invisible(exact)[:, positions] / sigma
    reference = anchor[:, positions]
    rotation = reference.conj() / reference.abs().clamp_min(1e-8)

    def as_features(phase_signal):
        local = transplant_phase(observed, phase_signal) * rotation
        signed = torch.cat((local.real.asinh(), local.imag.asinh()), dim=-1).movedim(-1, -2)
        return replace_phase(inputs, signed)

    reversed_phase = replace_phase(inputs, -inputs[0][:, :, -SIGNED_CHANNELS:])
    return as_features(signal), as_features(observed - signal), reversed_phase


@torch.no_grad()
def evaluate(head, dura, reader, threshold, learned, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    anchor, removed, active = terms[2:]
    controls = learned.parent(*terms)
    inputs, _ = direction_inputs(learned.aperture, terms, controls, learned.evidence)
    start = controls[-1]
    power_head, signed_head = learned.heads.values()
    power, _, _ = power_head(learned.aperture, inputs_for_arm(inputs, 'native_power'), removed)
    signed, maximum, dose = signed_head(learned.aperture, inputs, removed)
    cases = phase_alternatives(learned.evidence, terms[0], reference / scale, start, inputs)
    interventions = [signed_head(learned.aperture, case, removed) for case in cases]
    if any(not torch.equal(alt_dose, dose) for _, _, alt_dose in interventions):
        raise ValueError('Replacing the signed phase must preserve the learned dose score')
    shared = match_chirp_dose(signed, (maximum, *(limit for _, limit, _ in interventions)))
    native_points = (anchor, start, start + power, start + signed, *(start + edit for edit in shared))
    waves = (raw, reference, *(keep_low_noise(raw, wave * scale, active) for wave in native_points))
    windows = tuple(native_aperture(native_numpy(wave)) for wave in waves)
    norm = np.square(np.abs(windows[1])).mean((1, 2)).clip(1e-12)
    errors = np.stack([np.square(np.abs(wave - windows[1])).mean((1, 2)) / norm for wave in windows], axis=1)
    if len(windows) != len(MODES) or not np.isfinite(errors).all():
        raise ValueError('Incomplete or nonfinite native phase counterfactual')
    return np.stack([readout(reader, wave) for wave in windows]), errors


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_native_phase_oracle', run_root=str(runs / RUN),
              release_root=str(releases / f'{RUN}-release'), direction_dose_root=str(runs / R31_NATIVE_EVIDENCE_RUN),
              training_release_root=str(releases / f'{TRAIN_RUN}-release'), allowed_gpus=[3, 6, 1])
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
        predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=True, label=LABEL)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=PHASE_ANCHOR_MODE)


if __name__ == '__main__':
    main()

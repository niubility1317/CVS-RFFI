"""Source-only dose counterfactuals with the learned native chirp directions fixed."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, write

from .data import SOURCE, VIEWS
from .full_packet_views import native
from .publish import release, release_commit
from .runner import activate
from .w24_factor_audit import panel
from .w24_observation_anchor_run import (
    PHASE_ANCHOR_MODE, R31_DIRECTION_DOSE_MODES, R31_DIRECTION_DOSE_RUN, TRAIN_RUN, bind_redraw_simulator, frozen,
)
from .w24_observation_aperture_audit import native_aperture, native_numpy, readout
from .w24_observation_context_audit import score
from .w24_observation_residual import keep_low_noise
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, components, dispatch
from .w24_r31_aperture_complement import native_edit, restrict, shape_inputs
from .w24_r31_direction_dose_fit import ARMS, frozen_direction_dose, ideal_dose, scale_chirps
from .w24_r31_residual_split_fit import r31_terms
from .w24_r31_risk_span import runtime_config as span_runtime


RUN = '20261208-diagnostic-lora-dura-r31-learned-dose-s2026120773-r01'
SCENES = (VIEWS[0], VIEWS[1], VIEWS[-1])
CONTROLS = ('direct', 'exact_noise', PHASE_ANCHOR_MODE, 'r31_window_risk_mix', *R31_DIRECTION_DOSE_MODES)
DOSES = ('maximum', 'teacher', 'exact')
MODES = (*CONTROLS, *(f'{arm}_{kind}' for arm in ARMS for kind in DOSES))


def alternate_doses(maximum, teacher, exact):
    teacher_fraction, _ = ideal_dose(maximum, teacher)
    exact_fraction, _ = ideal_dose(maximum, exact)
    return maximum, scale_chirps(maximum, teacher_fraction), scale_chirps(maximum, exact_fraction)


@torch.no_grad()
def evaluate(head, dura, reader, threshold, learned, raw, reference):
    terms, scale = r31_terms(dura, head, threshold, raw)
    anchor, removed, active = terms[2:]
    controls = learned.parent(*terms)
    inputs, base = shape_inputs(learned.aperture, terms, controls, compact=True)
    start = controls[-1]
    target = reference / scale
    budget, gains = inputs[3], inputs[5]
    teacher = native_edit(learned.aperture, restrict(learned.aperture.aperture(target) - base, gains, budget, active), removed)
    actual = [learned.heads[arm](learned.aperture, inputs, removed) for arm in ARMS]
    current = tuple(edit for edit, _, _ in actual)
    alternate = tuple(edit for _, maximum, _ in actual for edit in alternate_doses(maximum, teacher, target - start))
    native_points = (anchor, start, *(start + edit for edit in (*current, *alternate)))
    waves = (raw, reference, *(keep_low_noise(raw, wave * scale, active) for wave in native_points))
    windows = tuple(native_aperture(native_numpy(wave)) for wave in waves)
    power = np.square(np.abs(windows[1])).mean((1, 2)).clip(1e-12)
    errors = np.stack([np.square(np.abs(wave - windows[1])).mean((1, 2)) / power for wave in windows], axis=1)
    if len(windows) != len(MODES) or not np.isfinite(errors).all():
        raise ValueError('Incomplete or nonfinite fixed-direction dose counterfactual')
    return np.stack([readout(reader, wave) for wave in windows]), errors


@torch.no_grad()
def predict_frozen(rt, evaluate_case, scenes, controls, modes, *, native_evidence, label,
                   case_generator=components, control_views=VIEWS, diagnostic_metrics=()):
    activate(rt)
    root, source, prior = (Path(rt[key]) for key in ('run_root', 'source_root', 'direction_dose_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    learned = frozen_direction_dose(dict(rt, run_root=str(prior), r31_native_evidence=native_evidence), contract)

    def run(batch):
        waves = (as_iq(np.stack(items)) for items in zip(*batch, strict=True))
        return evaluate_case(head, dura, reader, threshold, learned, *waves)

    smoke_case = (0, SOURCE[0], native(source, 'U_s', contract['counts']['U_s'])[0])
    redraw = rt.get('fixed_noise_redraw', False)
    if redraw:
        legacy = components(WAVEFORM_NAMESPACE, VIEWS[-1], smoke_case)
        bind_redraw_simulator(rt['release_root'])
    sample = case_generator(WAVEFORM_NAMESPACE, VIEWS[-1], smoke_case)
    if redraw and (len(sample) < 4 or not all(np.array_equal(a, b) for a, b in zip(legacy, sample[:2], strict=True))
                   or any(np.array_equal(sample[0], draw) for draw in sample[2:])):
        raise ValueError('Fixed-action redraw must reproduce the primary observation and exact reference')
    result, *_ = run([sample])
    if result.shape != (len(modes), 1):
        raise ValueError('Real U smoke did not produce all source counterfactual readouts')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', fixed_noise_redraw=redraw, target_reads=0))
    print(f'{label}_SMOKE PASS', flush=True)
    rows, rx, ids = panel(source, contract)
    control_root = Path(rt.get('source_controls_root', prior))
    stamp = read(control_root / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(control_views), 0, 0,
    ):
        raise ValueError('Complete frozen parent source panel is required')
    selected = [stamp['modes'].index(mode) for mode in controls]
    with np.load(control_root / 'predictions.npz', allow_pickle=False) as archive:
        old = {scene: archive[scene][selected] for scene in scenes}
    data = native(source, 'V', contract['counts']['V'])
    packets = [(int(i), SOURCE[int(j)], data[i]) for i, j in zip(rows, rx, strict=True)]
    predictions, wave_error, diagnostics = {}, {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in scenes:
            stream = pool.map(partial(case_generator, WAVEFORM_NAMESPACE, scene), packets)
            slices = [run([next(stream) for _ in range(min(BATCH, len(rows) - start))])
                      for start in range(0, len(rows), BATCH)]
            guesses, errors, *extra = zip(*slices, strict=True)
            predictions[scene] = np.concatenate(guesses, axis=1)
            if not np.array_equal(predictions[scene][:len(controls)], old[scene]):
                raise ValueError(f'Frozen parent source controls do not match in {scene}')
            wave_error[scene] = np.concatenate(errors).mean(0).tolist()
            if diagnostic_metrics:
                values = np.concatenate(extra[0])
                if values.shape != (len(rows), len(diagnostic_metrics)) or not np.isfinite(values).all():
                    raise ValueError(f'Invalid frozen source diagnostic metrics in {scene}')
                diagnostics[scene] = values.mean(0).tolist()
            print(f'{label}_PREDICTED', scene, len(rows), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    waveform = dict(metrics=list(modes), by_scene=wave_error, target_reads=0)
    if diagnostics:
        waveform['diagnostics'] = dict(metrics=list(diagnostic_metrics), by_scene=diagnostics)
    write(root / 'waveform.json', waveform)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(modes), views=list(scenes), source_truth_reads=0, target_reads=0))


def predict(rt):
    predict_frozen(rt, evaluate, SCENES, CONTROLS, MODES, native_evidence=False, label='R31_LEARNED_DOSE_ORACLE')


def runtime_config(context, commit):
    rt = span_runtime(context, commit)
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_r31_direction_dose_oracle', run_root=str(runs / RUN),
              release_root=str(releases / f'{RUN}-release'), direction_dose_root=str(runs / R31_DIRECTION_DOSE_RUN),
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
        dispatch(args.runtime, rt, worker_module=rt['runner'], worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        score(rt, scenes=SCENES, modes=MODES, reference=PHASE_ANCHOR_MODE)


if __name__ == '__main__':
    main()

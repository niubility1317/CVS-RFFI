"""Source-only oracle audit of the local phase correction and DURA unroll."""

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
from .runner import activate
from .w24_factor_audit import AUG_RUN, panel
from .w24_multiscale_phase import MultiscalePhaseResidual, cap_chirp_edit
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import (
    EXACT_PHASE_ANCHOR_MODE, PHASE_ANCHOR_MODE, RECOVERY_CHANNEL_RUN, PEER_WIENER_RUN,
    WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_PHASE_RUN, WIENER_SHAPE_RUN, frozen,
)
from .w24_observation_context_audit import SCENES, score
from .w24_observation_residual import (
    CHIRP_POINTS, anchored_unroll, chirp_shape, keep_low_noise, observation_context, offband_power,
    phase_preserving_projection,
)
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, class_ids, components, dispatch


RUN = '20261208-diagnostic-lora-dura-phase-ceiling-s2026112559-r01'
MODES = ('direct', 'exact_noise', 'r31', 'learned', 'learned_unroll', 'same_dose_phase', 'capped_phase',
         'capped_phase_unroll', 'uncapped_phase', 'capped_shape', 'uncapped_shape', 'exact_unroll')
WAVE_METRICS = (*MODES, 'capped_chirp_fraction', 'active')


def exact_edits(measured, exact, removed, learned):
    error = measured - exact
    phase = MultiscalePhaseResidual.phase_target(error, measured)
    shape = chirp_shape(error, measured)
    return (cap_chirp_edit(phase, learned), cap_chirp_edit(phase, removed), phase,
            cap_chirp_edit(shape, removed), shape)


def readouts(head, dura, threshold, raw, exact):
    scale, y, received, coarse, action, variance, predicted = observation_context(dura, raw)
    reference = exact / scale
    removed, logvar = head.parent_terms(y, predicted)
    measured = y - removed
    learned_edit = head.removed_delta(y, predicted, removed, logvar)
    matched, capped, phase, capped_shape, shape = exact_edits(measured, reference, removed, learned_edit)
    learned_noise = removed + learned_edit
    capped_noise = removed + capped

    def unroll(estimate, measurement):
        return anchored_unroll(dura, received, coarse, action, variance, measurement, estimate,
                               projection=phase_preserving_projection)

    learned = y - learned_noise
    best_phase = y - capped_noise
    active = offband_power(y) > threshold
    outputs = (
        y, reference, measured, learned, unroll(learned_noise, learned), measured - matched, best_phase,
        unroll(capped_noise, best_phase), measured - phase, measured - capped_shape, measured - shape,
        unroll(y - reference, reference),
    )
    exact_modes = ('direct', 'exact_noise', 'exact_unroll')
    effective = tuple(value if mode in exact_modes else keep_low_noise(y, value, active)
                      for mode, value in zip(MODES, outputs, strict=True))
    errors = [(value - reference).abs().square().mean(-1) for value in effective]
    phase_norm, radius = (x.unflatten(-1, (-1, CHIRP_POINTS)).norm(dim=-1) for x in (phase, removed))
    fraction = (phase_norm > radius).float().mean(-1) * active
    candidates = (keep_low_noise(raw, value * scale, active) for value in outputs[2:-1])
    waveforms = (raw, exact, *candidates, outputs[-1] * scale)
    return waveforms, torch.stack((*errors, fraction, active.float()), dim=-1)


def archived_controls(root, ids, names):
    stamp = read(root / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
    ):
        raise ValueError('Expected frozen same-row source controls without truth access')
    indices = [stamp['modes'].index(name) for name in names]
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        return {scene: archive[scene][indices] for scene in SCENES}


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source = (Path(rt[name]) for name in ('run_root', 'source_root'))
    head, dura, reader, threshold, contract = frozen(rt)

    def evaluate(batch):
        raw, exact = (as_iq(np.stack(x)) for x in zip(*batch, strict=True))
        output, metrics = readouts(head, dura, threshold, raw, exact)
        if not metrics.isfinite().all():
            raise ValueError('Nonfinite source phase-ceiling metrics')
        return np.stack([class_ids(reader, waveform) for waveform in output]), metrics.tolist()

    packet = native(source, 'U_s', contract['counts']['U_s'])[0]
    smoke = components(WAVEFORM_NAMESPACE, SCENES[-1], (0, SOURCE[0], packet))
    predicted, _ = evaluate([smoke])
    if predicted.shape != (len(MODES), 1):
        raise ValueError('Phase-ceiling smoke did not produce all readouts')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('OBSERVATION_PHASE_CEILING_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    r31 = archived_controls(Path(rt['wiener_shape_fit_root']), ids, ('chirp_noise_only',))
    r71 = archived_controls(Path(rt['fit_root']), ids, (
        'direct', 'exact_noise', 'chirp_noise_only', PHASE_ANCHOR_MODE, EXACT_PHASE_ANCHOR_MODE,
    ))
    controls = [MODES.index(mode) for mode in ('r31', 'direct', 'exact_noise', 'learned', 'learned_unroll', 'exact_unroll')]
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions, waveform = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), jobs)
            guesses, moments = [], []
            for start in range(0, len(jobs), BATCH):
                batch = [next(stream) for _ in range(min(BATCH, len(jobs) - start))]
                decisions, metrics = evaluate(batch)
                guesses.append(decisions)
                moments.extend(metrics)
            predictions[scene] = np.concatenate(guesses, axis=1)
            if not np.array_equal(predictions[scene][controls], np.concatenate((r31[scene], r71[scene]))):
                raise ValueError(f'Phase-ceiling diagnostic did not reproduce frozen decisions at {scene}')
            measurements = np.asarray(moments)
            active = measurements[:, -1].astype(bool)
            waveform[scene] = dict(active=int(active.sum()), mean=measurements.mean(0).tolist(),
                                   active_mean=measurements[active].mean(0).tolist() if active.any() else None)
            print('OBSERVATION_PHASE_CEILING_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'waveform.json', dict(metrics=list(WAVE_METRICS), by_scene=waveform, target_reads=0))
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(SCENES), source_truth_reads=0, target_reads=0))


def runtime_config(context, commit):
    rt = {key: context[key] for key in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    rt.update(run_id=RUN, runner=f'{__package__}.w24_phase_ceiling_audit', code_commit=commit,
              run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
              source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
              classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
              w24_release_root=str(releases / f'{W24_RUN}-release'), fit_root=str(runs / RECOVERY_CHANNEL_RUN),
              wiener_shape_fit_root=str(runs / WIENER_SHAPE_RUN), wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN),
              wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN), wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN),
              wiener_fit_root=str(runs / PEER_WIENER_RUN), wiener_exact_shape=True, paired_identity=True,
              peer_reference=True, expanded_peer=True, center_phase=True, noise_redraw=True, multiscale_phase=True,
              signature_phase=True, signature_distill=True, recovery_cross_channel=True, allowed_gpus=[3, 7, 0, 2, 6])
    rt['external_releases'] = [rt[key] for key in ('source_root', 'classifier_root', 'dura_parent',
        'w24_release_root', 'fit_root', 'wiener_shape_fit_root', 'wiener_debias_fit_root', 'wiener_complex_fit_root',
        'wiener_phase_fit_root', 'wiener_fit_root')]
    return rt


def main():
    from .publish import release, release_commit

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
        score(rt, modes=MODES, reference='r31')


if __name__ == '__main__':
    main()

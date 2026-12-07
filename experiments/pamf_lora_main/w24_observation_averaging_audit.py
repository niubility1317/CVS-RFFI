"""Measure source recognition with independent observations of one LoRa receive signal."""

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
from .full_packet_views import native, source_contract
from .runner import activate
from .w24_factor_audit import AUG_RUN, load_classifier, panel, trace_components
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import (
    COHERENT_PHASE_RUN, PEER_WIENER_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_PHASE_RUN,
    bind_redraw_simulator, frozen,
)
from .w24_observation_context_audit import SCENES, score
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, keep_low_noise, observation_context, offband_power
from .w24_observation_residual_source import BATCH, DEVICE, WAVEFORM_NAMESPACE, as_iq, class_ids, dispatch


RUN = '20261207-diagnostic-lora-dura-fixed-observation-averaging-s2026112559-r01'
BIAS_RUN = '20261208-diagnostic-lora-dura-complex-bias-s2026112559-r01'
BIAS_GEOMETRY_RUN = '20261208-diagnostic-lora-dura-debias-geometry-s2026112559-r01'
SHAPE_ANCHOR_ORACLE_RUN = '20261208-diagnostic-lora-dura-shape-anchor-oracle-s2026112559-r01'
COUNTS = (2, 4, 8, 16)
MODES = ('direct', 'exact_noise', *(f'average_{n}' for n in COUNTS))
BIAS_DRAWS = 12
BIAS_MODES = ('direct', 'exact_noise', 'chirp_noise_only', 'denoise_exact_input',
              'mean_restored', 'remove_mean_bias', 'average_redrawn_raw')
BIAS_GEOMETRY_MODES = (*BIAS_MODES, 'remove_packet_gain', 'remove_chirp_relative_gain',
                       'remove_waveform_shape', 'remove_all_chirp_gain')
SHAPE_ANCHOR_ORACLE_MODES = (*BIAS_MODES, 'remove_waveform_shape', 'remove_anchored_shape_bias',
                            'remove_anchored_exact_shape')
BIAS_METRICS = ('squared_bias_cross_estimate', 'output_noise_variance', 'primary_relative_squared_error')
BIAS_GEOMETRY_METRICS = ('packet_gain_bias_power', 'chirp_relative_gain_bias_power', 'waveform_shape_bias_power')
SHAPE_ANCHOR_ORACLE_METRICS = ('reference_shape_bias_power', 'retained_shape_bias_power',
                              'remaining_exact_shape_error_power')


def averaged_views(views):
    return (views[:count].mean(axis=0) for count in COUNTS)


def observations(scene, item):
    row, receiver, clean = item
    if scene == 'clean':
        return (clean,) * len(MODES)
    primary, signal, _, *redrawn = trace_components(clean, scene, receiver, row, WAVEFORM_NAMESPACE,
                                                   redraw=COUNTS[-1] - 1)
    views = np.stack((primary, *redrawn))
    return tuple(x.astype(np.complex64, copy=False) for x in (primary, signal, *averaged_views(views)))


def bias_observations(scene, item):
    row, receiver, clean = item
    if scene == 'clean':
        return (clean,) * (BIAS_DRAWS + 2)
    primary, signal, _, *redrawn = trace_components(clean, scene, receiver, row, WAVEFORM_NAMESPACE,
                                                   redraw=BIAS_DRAWS)
    return (primary, signal.astype(np.complex64), *redrawn)


def bias_contrasts(learned, reference, repeated):
    # Draws exclude the primary observation. Independent half means give a
    # cross-product estimate of squared bias without their sampling variance.
    early, late = (group.mean(0) for group in repeated.chunk(2))
    mean = (early + late) * .5
    first, second = early - reference, late - reference
    power = reference.abs().square().mean(-1).clamp_min(1e-12)
    values = ((first * second.conj()).real.mean(-1),
              (repeated - mean).abs().square().mean((0, -1)) * (len(repeated) / (len(repeated) - 1)),
              (learned - reference).abs().square().mean(-1))
    return mean, learned - (mean - reference), torch.stack(values, dim=-1) / power[:, None]


def bias_geometry(bias, reference):
    def along_reference(delta, wave):
        gain = (delta * wave.conj()).sum(-1, keepdim=True)
        return wave * gain / wave.abs().square().sum(-1, keepdim=True).clamp_min(1e-12)

    common = along_reference(bias, reference)
    per_chirp = along_reference(bias.unflatten(-1, (-1, CHIRP_POINTS)),
                                reference.unflatten(-1, (-1, CHIRP_POINTS))).flatten(-2)
    return common, per_chirp - common, bias - per_chirp, per_chirp


def anchored_shape_oracles(learned, exact, bias):
    shape = chirp_shape(bias, exact)
    feasible = chirp_shape(shape, learned)
    exact_edit = chirp_shape(learned - exact, learned)
    outputs = (learned - shape, learned - feasible, learned - exact_edit)
    return outputs, (shape, feasible, outputs[-1] - exact)


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source, baseline = (Path(rt[k]) for k in ('run_root', 'source_root', 'source_baseline'))
    audit_bias = rt.get('audit_bias', False)
    study_geometry = rt.get('bias_geometry', False)
    study_anchor = rt.get('shape_anchor_oracle', False)
    modes = (SHAPE_ANCHOR_ORACLE_MODES if study_anchor else BIAS_GEOMETRY_MODES if study_geometry
             else BIAS_MODES if audit_bias else MODES)
    if audit_bias:
        head, dura, reader, threshold, contract = frozen(rt)
        source_views = bias_observations
    else:
        contract = source_contract(source)
        reader = load_classifier(rt, contract, DEVICE)
        source_views = observations

    def restored(raw):
        scale, y, *_, predicted = observation_context(dura, raw)
        return keep_low_noise(raw, (y - head(y, predicted)) * scale, offband_power(y) > threshold)

    def readouts(waves):
        if audit_bias:
            raw, exact, *redrawn = waves
            learned, silent = restored(raw), restored(exact)
            estimates = torch.stack([restored(w) for w in redrawn])
            mean, debiased, power = bias_contrasts(learned, exact, estimates)
            waves = (raw, exact, learned, silent, mean, debiased, torch.stack(redrawn).mean(0))
            if study_geometry:
                components = bias_geometry(mean - exact, exact)
                waves += tuple(learned - value for value in components)
                # Split the two independent halves before estimating component power.
                first, second = (bias_geometry(group.mean(0) - exact, exact) for group in estimates.chunk(2))
                component_power = [(x * y.conj()).real.mean(-1) for x, y in zip(first[:3], second[:3], strict=True)]
                relative = torch.stack(component_power, dim=-1) / exact.abs().square().mean(-1, keepdim=True).clamp_min(1e-12)
                power = torch.cat((power, relative), dim=-1)
            if study_anchor:
                outputs, edits = anchored_shape_oracles(learned, exact, mean - exact)
                waves += outputs
                relative = torch.stack([x.abs().square().mean(-1) for x in edits], dim=-1)
                relative = relative / exact.abs().square().mean(-1, keepdim=True).clamp_min(1e-12)
                power = torch.cat((power, relative), dim=-1)
        else:
            power = None
        return np.stack([class_ids(reader, w) for w in waves]), power

    u = native(source, 'U_s', contract['counts']['U_s'])[0]
    scene = SCENES[-1]
    legacy, reference, _ = trace_components(u, scene, SOURCE[0], 0, WAVEFORM_NAMESPACE)
    bind_redraw_simulator(rt['release_root'])
    fixed = source_views(scene, (0, SOURCE[0], u))
    if not np.array_equal(fixed[0], legacy) or not np.array_equal(fixed[1], reference.astype(np.complex64)):
        raise ValueError('Both primary and noiseless source IQ must replay the archived simulator')
    ids_smoke, power_smoke = readouts(tuple(as_iq(x[None]) for x in fixed))
    if (np.array_equal(fixed[0], fixed[2]) or ids_smoke.shape != (len(modes), 1)
            or (audit_bias and not power_smoke.isfinite().all())):
        raise ValueError('Real averaging smoke must change the primary and process every readout')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, primary_replay=True))
    print('OBSERVATION_AVERAGING_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    stamp = read(baseline / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
    ):
        raise ValueError('Expected matching frozen source controls')
    selected = [stamp['modes'].index(name) for name in modes[:3 if audit_bias else 2]]
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions, waveform = {}, {}
    with np.load(baseline / 'predictions.npz', allow_pickle=False) as previous, ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(source_views, scene), jobs)
            batches, powers = [], []
            for start in range(0, len(jobs), BATCH):
                signals = zip(*(next(stream) for _ in range(min(BATCH, len(jobs) - start))), strict=True)
                decisions, power = readouts(tuple(as_iq(np.stack(x)) for x in signals))
                batches.append(decisions)
                if audit_bias:
                    powers.extend(power.tolist())
            views = np.concatenate(batches, axis=1)
            if not np.array_equal(views[:len(selected)], previous[scene][selected]):
                raise ValueError(f'Registered source decision replay changed at {scene}')
            predictions[scene] = views
            if audit_bias:
                moments = np.asarray(powers, dtype=np.float64)
                if not np.isfinite(moments).all():
                    raise ValueError(f'Nonfinite source deviation at {scene}')
                waveform[scene] = moments.mean(0).tolist()
            print('OBSERVATION_AVERAGING_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(modes), views=list(SCENES), source_truth_reads=0, target_reads=0))
    if audit_bias:
        extra = BIAS_GEOMETRY_METRICS if study_geometry else SHAPE_ANCHOR_ORACLE_METRICS if study_anchor else ()
        metrics = (*BIAS_METRICS, *extra)
        write(root / 'waveform.json', dict(draws=BIAS_DRAWS, target_reads=0, metrics=list(metrics), by_scene=waveform))


def main():
    from .publish import release, release_commit

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('publish', 'dispatch', 'predict-audit', 'score-audit'))
    parser.add_argument('runtime', type=Path)
    parser.add_argument('--output', type=Path)
    parser.add_argument('--ssh-config', type=Path)
    diagnostic = parser.add_mutually_exclusive_group()
    diagnostic.add_argument('--estimator-bias', action='store_true')
    diagnostic.add_argument('--bias-geometry', action='store_true')
    diagnostic.add_argument('--shape-anchor-oracle', action='store_true')
    args = parser.parse_args()
    rt = read(args.runtime)
    if args.phase == 'publish':
        rt = {key: rt[key] for key in ('project', 'python', 'frozen_sources')}
        project = PurePosixPath(rt['project'])
        runs, releases = project / 'runs', project / 'releases'
        use_debias = args.bias_geometry or args.shape_anchor_oracle
        audit_bias = args.estimator_bias or use_debias
        run = (SHAPE_ANCHOR_ORACLE_RUN if args.shape_anchor_oracle else BIAS_GEOMETRY_RUN if args.bias_geometry
               else BIAS_RUN if audit_bias else RUN)
        source_run = WIENER_DEBIAS_RUN if use_debias else WIENER_COMPLEX_RUN if audit_bias else COHERENT_PHASE_RUN
        rt.update(run_id=run, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / run), release_root=str(releases / f'{run}-release'),
                  source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
                  classifier_root=str(runs / AUG_RUN), source_baseline=str(runs / source_run),
                  w24_release_root=str(releases / f'{W24_RUN}-release'),
                  allowed_gpus=[3, 0, 2, 6, 7] if audit_bias else [7, 0, 2, 6],
                  audit_bias=audit_bias, bias_geometry=args.bias_geometry, shape_anchor_oracle=args.shape_anchor_oracle)
        rt['external_releases'] = [rt[k] for k in ('source_root', 'classifier_root', 'source_baseline', 'w24_release_root')]
        if audit_bias:
            rt.update(fit_root=rt['source_baseline'], dura_parent=str(runs / DURA_RUN),
                      wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
                      wiener_complex=not use_debias, paired_identity=True, peer_reference=True,
                      expanded_peer=True, center_phase=True)
            rt['external_releases'].extend(rt[k] for k in ('dura_parent', 'wiener_phase_fit_root', 'wiener_fit_root'))
        if use_debias:
            rt.update(wiener_debias=True, wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN), noise_redraw=True)
            rt['external_releases'].append(rt['wiener_complex_fit_root'])
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        if rt.get('shape_anchor_oracle', False):
            score(rt, modes=SHAPE_ANCHOR_ORACLE_MODES, reference='chirp_noise_only')
        elif rt.get('bias_geometry', False):
            score(rt, modes=BIAS_GEOMETRY_MODES, reference='chirp_noise_only')
        elif rt.get('audit_bias', False):
            score(rt, modes=BIAS_MODES, reference='chirp_noise_only')
        else:
            score(rt, modes=MODES, reference='direct')


if __name__ == '__main__':
    main()

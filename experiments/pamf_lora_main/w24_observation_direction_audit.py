"""Diagnose LoRa edits by separating useful direction and transverse error."""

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
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_native_training import DURA_RUN
from .w24_observation_anchor_run import (
    PEER_WIENER_RUN, WIENER_COMPLEX_RUN, WIENER_DEBIAS_RUN, WIENER_EXACT_PEER_RUN,
    WIENER_PHASE_RUN, WIENER_SHAPE_RUN, frozen,
)
from .w24_observation_context_audit import SCENES, score
from .w24_observation_residual import CHIRP_POINTS, chirp_shape, keep_low_noise, observation_context, offband_power
from .w24_observation_residual_source import BATCH, WAVEFORM_NAMESPACE, as_iq, class_ids, components, dispatch


RUN = '20261208-diagnostic-lora-dura-exact-peer-direction-s2026112559-r01'
MODES = ('direct', 'exact_noise', 'shape_parent', 'learned', 'half_learned',
         'oracle_aligned_only', 'oracle_transverse_only', 'half_exact_shape', 'exact_shape')
METRICS = ('learned_edit_power', 'aligned_edit_power', 'transverse_edit_power',
           'oracle_edit_power', 'error_after_learned', 'error_after_aligned', 'error_after_half_learned')


def split_direction(edit, exact_edit):
    """Real projection onto the feasible oracle direction within each chirp."""
    observed = edit.unflatten(-1, (-1, CHIRP_POINTS))
    reference = exact_edit.reshape_as(observed)
    energy = reference.abs().square().sum(-1, keepdim=True)
    coefficient = (observed * reference.conj()).real.sum(-1, keepdim=True) / energy.clamp_min(1e-12)
    aligned = (coefficient * reference).flatten(-2)
    return aligned, edit - aligned


def readouts(head, dura, threshold, raw, exact):
    scale, y, *_, predicted = observation_context(dura, raw)
    removed, log_variance = head.parent_terms(y, predicted)
    parent = y - removed
    learned = y - (removed + head.removed_delta(y, predicted, removed, log_variance))
    edit = parent - learned
    oracle = chirp_shape(parent - exact / scale, parent)
    aligned, transverse = split_direction(edit, oracle)
    active = offband_power(y) > threshold
    proposals = (parent, learned, parent - .5 * edit, parent - aligned,
                 parent - transverse, parent - .5 * oracle, parent - oracle)
    inputs = (raw, exact, *(keep_low_noise(raw, p * scale, active) for p in proposals))
    reference = exact / scale
    metrics = (edit, aligned, transverse, oracle,
               proposals[1] - reference, proposals[3] - reference, proposals[2] - reference)
    normalized = torch.stack([x.abs().square().mean(-1) for x in metrics], dim=-1)
    return inputs, normalized


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source = (Path(rt[k]) for k in ('run_root', 'source_root'))
    head, dura, reader, threshold, contract = frozen(rt)
    def evaluate(batch):
        raw, exact = (as_iq(np.stack(x)) for x in zip(*batch, strict=True))
        outputs, metrics = readouts(head, dura, threshold, raw, exact)
        if not torch.isfinite(metrics).all():
            raise ValueError('Nonfinite source shape direction metrics')
        return np.stack([class_ids(reader, waveform) for waveform in outputs]), metrics.tolist()

    raw = native(source, 'U_s', contract['counts']['U_s'])[0]
    smoke = components(WAVEFORM_NAMESPACE, SCENES[-1], (0, SOURCE[0], raw))
    guesses, _ = evaluate([smoke])
    if guesses.shape != (len(MODES), 1):
        raise ValueError('Real source-only shape direction smoke returned the wrong modes')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('OBSERVATION_SHAPE_DIRECTION_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    archives = (Path(rt['wiener_shape_fit_root']), Path(rt['fit_root']))
    expected_rows = []
    for path, expected_modes in zip(archives, (('chirp_noise_only',), ('direct', 'exact_noise', 'chirp_noise_only')), strict=True):
        stamp = read(path / 'source-predictions.json')
        if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
            'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
        ):
            raise ValueError('Expected both frozen, same-row source controls')
        indices = [stamp['modes'].index(mode) for mode in expected_modes]
        with np.load(path / 'predictions.npz', allow_pickle=False) as archive:
            expected_rows.append({scene: archive[scene][indices] for scene in SCENES})
    parent, new = expected_rows
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions, waveform = {}, {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(components, WAVEFORM_NAMESPACE, scene), jobs)
            chunks, powers = [], []
            for start in range(0, len(jobs), BATCH):
                batch = [next(stream) for _ in range(min(BATCH, len(jobs) - start))]
                guesses, energy = evaluate(batch)
                chunks.append(guesses)
                powers.extend(energy)
            values = np.concatenate(chunks, axis=1)
            if not np.array_equal(values[:4], np.concatenate((new[scene][:2], parent[scene], new[scene][2:]))):
                raise ValueError(f'Shape direction diagnostics failed to reproduce the registered source baseline at {scene}')
            predictions[scene] = values
            waveform[scene] = np.asarray(powers).mean(0).tolist()
            print('OBSERVATION_SHAPE_DIRECTION_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'waveform.json', dict(metrics=list(METRICS), by_scene=waveform, target_reads=0))
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(SCENES), source_truth_reads=0, target_reads=0))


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
        rt = {key: rt[key] for key in ('project', 'python', 'frozen_sources')}
        project = PurePosixPath(rt['project'])
        runs, releases = project / 'runs', project / 'releases'
        rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
                  source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
                  classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                  w24_release_root=str(releases / f'{W24_RUN}-release'),
                  fit_root=str(runs / WIENER_EXACT_PEER_RUN), wiener_shape_fit_root=str(runs / WIENER_SHAPE_RUN),
                  wiener_debias_fit_root=str(runs / WIENER_DEBIAS_RUN), wiener_complex_fit_root=str(runs / WIENER_COMPLEX_RUN),
                  wiener_phase_fit_root=str(runs / WIENER_PHASE_RUN), wiener_fit_root=str(runs / PEER_WIENER_RUN),
                  wiener_exact_shape=True, exact_peer=True, paired_identity=True, peer_reference=True,
                  expanded_peer=True, center_phase=True, allowed_gpus=[7, 3, 0, 2, 6])
        rt['external_releases'] = [rt[k] for k in (
            'source_root', 'classifier_root', 'dura_parent', 'w24_release_root', 'fit_root', 'wiener_shape_fit_root',
            'wiener_debias_fit_root', 'wiener_complex_fit_root', 'wiener_phase_fit_root', 'wiener_fit_root')]
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        score(rt, modes=MODES, reference='learned')


if __name__ == '__main__':
    main()

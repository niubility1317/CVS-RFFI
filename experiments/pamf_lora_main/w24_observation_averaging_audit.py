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
from .w24_observation_anchor_run import COHERENT_PHASE_RUN, bind_redraw_simulator
from .w24_observation_context_audit import SCENES, score
from .w24_observation_residual_source import BATCH, DEVICE, WAVEFORM_NAMESPACE, as_iq, class_ids, dispatch


RUN = '20261207-diagnostic-lora-dura-fixed-observation-averaging-s2026112559-r01'
COUNTS = (2, 4, 8, 16)
MODES = ('direct', 'exact_noise', *(f'average_{n}' for n in COUNTS))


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


@torch.no_grad()
def predict(rt):
    activate(rt)
    root, source, baseline = (Path(rt[k]) for k in ('run_root', 'source_root', 'source_baseline'))
    contract = source_contract(source)
    reader = load_classifier(rt, contract, DEVICE)
    u = native(source, 'U_s', contract['counts']['U_s'])[0]
    scene = SCENES[-1]
    legacy, reference, _ = trace_components(u, scene, SOURCE[0], 0, WAVEFORM_NAMESPACE)
    bind_redraw_simulator(rt['release_root'])
    fixed = observations(scene, (0, SOURCE[0], u))
    if not np.array_equal(fixed[0], legacy) or not np.array_equal(fixed[1], reference.astype(np.complex64)):
        raise ValueError('Both primary and noiseless source IQ must replay the archived simulator')
    if np.array_equal(fixed[0], fixed[2]) or any(class_ids(reader, as_iq(x[None])).shape != (1,) for x in fixed):
        raise ValueError('Real averaging smoke must change the primary and process every readout')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0, primary_replay=True))
    print('OBSERVATION_AVERAGING_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    stamp = read(baseline / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
    ):
        raise ValueError('Expected matching frozen source controls')
    selected = [stamp['modes'].index(name) for name in MODES[:2]]
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions = {}
    with np.load(baseline / 'predictions.npz', allow_pickle=False) as previous, ThreadPoolExecutor(max_workers=6) as pool:
        for scene in SCENES:
            stream = pool.map(partial(observations, scene), jobs)
            batches = []
            for start in range(0, len(jobs), BATCH):
                signals = zip(*(next(stream) for _ in range(min(BATCH, len(jobs) - start))), strict=True)
                batches.append(np.stack([class_ids(reader, as_iq(np.stack(x))) for x in signals]))
            views = np.concatenate(batches, axis=1)
            if not np.array_equal(views[:2], previous[scene][selected]):
                raise ValueError(f'Primary or exact-noise replay changed at {scene}')
            predictions[scene] = views
            print('OBSERVATION_AVERAGING_PREDICTED', scene, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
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
                  classifier_root=str(runs / AUG_RUN), source_baseline=str(runs / COHERENT_PHASE_RUN),
                  w24_release_root=str(releases / f'{W24_RUN}-release'), allowed_gpus=[7, 0, 2, 6])
        rt['external_releases'] = [rt[k] for k in ('source_root', 'classifier_root', 'source_baseline', 'w24_release_root')]
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        predict(rt)
    else:
        score(rt, modes=MODES, reference='direct')


if __name__ == '__main__':
    main()

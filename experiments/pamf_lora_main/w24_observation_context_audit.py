"""Isolate the frozen R02, R07, and prior inputs on exact source observations."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

if not __package__:
    from experiments import pamf_lora_main

    pamf_lora_main.__path__.append(str(Path(__file__).resolve().parent))
    __package__ = 'experiments.pamf_lora_main'

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_restoration.models import pair

from .data import SOURCE, VIEWS
from .full_packet_views import native, source_contract
from .runner import activate
from .w24_factor_audit import AUG_RUN, PANEL_SEED, load_classifier, panel
from .w24_native_full import DATA_RUN, W24_RUN
from .w24_native_training import DURA_RUN, dura_model
from .w24_observation_anchor_run import PAIRED_RUN
from .w24_observation_residual import anchored_unroll, observation_context
from .w24_observation_residual_source import (
    BATCH, DEVICE, WAVEFORM_NAMESPACE, as_iq, class_ids, components, dispatch,
)


RUN = '20261207-diagnostic-lora-dura-observation-context-s2026112559-r01'
SCENES = ('clean', VIEWS[1], VIEWS[-1])
MODES = ('direct', 'exact_noise', 'exact_noise_anchored',
         'clean_coarse', 'clean_action', 'clean_prior_input', 'all_clean_context')


def contexts(dura, raw, exact):
    scale, y, noisy, coarse, action, variance, _ = observation_context(dura, raw)
    observed = exact / scale
    quiet = pair(observed)
    clean_coarse = dura.coarse(quiet)
    quiet_action, quiet_variance = dura.estimator(quiet, coarse)
    clean_action, clean_variance = dura.estimator(quiet, clean_coarse)
    rows = (
        (noisy, clean_coarse, action, variance),
        (noisy, coarse, quiet_action, quiet_variance),
        (quiet, coarse, action, variance),
        (quiet, clean_coarse, clean_action, clean_variance),
    )
    removed = y - observed
    return tuple(anchored_unroll(dura, *inputs, observed, removed) * scale for inputs in rows)


@torch.no_grad()
def predict(rt):
    root, source, previous = (Path(rt[k]) for k in ('run_root', 'source_root', 'source_baseline'))
    contract = source_contract(source)
    dura = dura_model(Path(rt['dura_parent']), contract, DEVICE).eval().requires_grad_(False)
    f = load_classifier(rt, contract, DEVICE)
    u = native(source, 'U_s', contract['counts']['U_s'])[0]
    observation, reference = components(WAVEFORM_NAMESPACE, SCENES[-1], (0, SOURCE[0], u))
    smoke = contexts(dura, as_iq(observation[None]), as_iq(reference[None]))
    if any(not x.isfinite().all() or class_ids(f, x).shape != (1,) for x in smoke):
        raise ValueError('True source checkpoint smoke failed')
    write(root / 'smoke.json', dict(status='PASS', source_role='U_s', target_reads=0))
    print('OBSERVATION_CONTEXT_SMOKE PASS', flush=True)

    rows, rx, ids = panel(source, contract)
    stamp = read(previous / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(VIEWS), 0, 0
    ):
        raise ValueError('Expected the frozen matching source control panel')
    selected = [stamp['modes'].index(name) for name in MODES[:3]]
    data = native(source, 'V', contract['counts']['V'])
    jobs = [(int(i), SOURCE[int(r)], data[i]) for i, r in zip(rows, rx, strict=True)]
    predictions = {}
    with np.load(previous / 'predictions.npz', allow_pickle=False) as old, ThreadPoolExecutor(max_workers=6) as pool:
        for view in SCENES:
            packets = pool.map(partial(components, WAVEFORM_NAMESPACE, view), jobs)
            base, variants = [], []
            for start in range(0, len(jobs), BATCH):
                raw, exact = (as_iq(np.stack(x)) for x in
                              zip(*(next(packets) for _ in range(min(BATCH, len(jobs) - start))), strict=True))
                base.append(np.stack([class_ids(f, x) for x in (raw, exact)]))
                variants.append(np.stack([class_ids(f, x) for x in contexts(dura, raw, exact)]))
            reference = old[view][selected]
            if not np.array_equal(np.concatenate(base, axis=1), reference[:2]):
                raise ValueError('Direct or exact additive-noise reference differs from the archived panel')
            predictions[view] = np.concatenate((reference, np.concatenate(variants, axis=1)), axis=0)
            print('OBSERVATION_CONTEXT_PREDICTED', view, len(jobs), flush=True)
    np.savez(root / 'predictions.npz', **predictions)
    write(root / 'source-predictions.json', dict(status='PREDICTIONS_FROZEN', physical_ids=ids,
          modes=list(MODES), views=list(SCENES), source_truth_reads=0, target_reads=0))


def score(rt, *, scenes=SCENES, modes=MODES, reference='exact_noise_anchored', menus=None):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent source scoring requires a CPU-only process')
    root, source = (Path(rt[k]) for k in ('run_root', 'source_root'))
    rows, rx, ids = panel(source, source_contract(source))
    stamp = read(root / 'source-predictions.json')
    if (stamp['status'], stamp['physical_ids'], stamp['views'], stamp['modes'],
            stamp['source_truth_reads'], stamp['target_reads']) != (
        'PREDICTIONS_FROZEN', ids, list(scenes), list(modes), 0, 0
    ):
        raise ValueError('Incomplete blind source predictions')
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        if set(archive.files) != set(scenes):
            raise ValueError('Source diagnostic scene coverage differs')
        predictions = np.stack([archive[v] for v in scenes])
    if (predictions.shape != (len(scenes), len(modes), len(ids)) or predictions.dtype.kind not in 'iu'
            or np.any((predictions < 0) | (predictions >= 10))):
        raise ValueError('Invalid class IDs or prediction shape')
    with np.load(source / 'V_metadata.npz', allow_pickle=False) as bundle:
        labels = bundle['y'][rows]
    hit = predictions == labels
    rng = np.random.default_rng(PANEL_SEED + 1)
    strata = [np.flatnonzero(rx == i) for i in range(len(SOURCE))]
    samples = np.concatenate([rng.choice(part, (2000, len(part))) for part in strata], axis=1)
    result = {}
    reference_index = modes.index(reference)
    change_key = 'net_vs_frozen_anchor' if reference == 'exact_noise_anchored' else 'net_vs_reference'
    for scene, row in zip(scenes, hit, strict=True):
        result[scene] = {}
        readouts = dict(zip(modes, row, strict=True))
        if menus:
            readouts.update((name, np.any(row[[modes.index(option) for option in options]], axis=0))
                            for name, options in menus.items())
        for mode, selected in readouts.items():
            delta = selected.astype(np.int16) - row[reference_index]
            result[scene][mode] = dict(correct=int(selected.sum()), improved=int((delta > 0).sum()), harmed=int((delta < 0).sum()),
                interval=np.quantile(delta[samples].sum(1), [.025, .975]).tolist(),
                net_by_receiver=dict(zip(SOURCE, [int(delta[s].sum()) for s in strata], strict=True)))
            result[scene][mode][change_key] = int(delta.sum())
    write(root / 'source-scores.json', dict(status='ANALYZED', truth_last=True, target_reads=0,
                                             physical_count=len(ids), reference=reference, scores=result))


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
        rt = {k: rt[k] for k in ('project', 'python', 'frozen_sources')}
        project = PurePosixPath(rt['project'])
        runs, releases = project / 'runs', project / 'releases'
        rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(Path.cwd()),
                  run_root=str(runs / RUN), release_root=str(releases / f'{RUN}-release'),
                  source_root=str(releases / f'{DATA_RUN}-release' / 'data' / 'source'),
                  classifier_root=str(runs / AUG_RUN), dura_parent=str(runs / DURA_RUN),
                  source_baseline=str(runs / PAIRED_RUN),
                  w24_release_root=str(releases / f'{W24_RUN}-release'), allowed_gpus=[7, 0, 2])
        rt['external_releases'] = [rt[k] for k in ('source_root', 'classifier_root', 'dura_parent',
                                   'source_baseline', 'w24_release_root')]
        release(Path.cwd(), args.output, rt, args.ssh_config)
    elif args.phase == 'dispatch':
        dispatch(args.runtime, rt, worker_module=__spec__.name, worker_file=__file__,
                 phases=('predict-audit', 'score-audit'))
    elif args.phase == 'predict-audit':
        activate(rt)
        predict(rt)
    else:
        score(rt)


if __name__ == '__main__':
    main()

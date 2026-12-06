"""Measure fixed source router ranking separately from its fallback threshold."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_input_restorer_screen as source_io
from experiments.pamf_lora_main import unified_packet_selector_screen as metrics
from experiments.pamf_lora_main import unified_phase_feedback_train as training
from experiments.pamf_lora_main import unified_routed_recovery_screen as parent
from experiments.pamf_lora_main import unified_window_projection_probe as projection
from experiments.pamf_lora_main import unified_window_restorer_screen as window_screen
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.unified_packet_selector import choose_route
from experiments.pamf_lora_main.unified_routed_recovery_model import ADVANTAGE, ROUTES, UnifiedRoutedRestorer


MODULE = 'experiments.pamf_lora_main.unified_routed_score_probe'
RUN = '20261130-phase1-unified-routed-score-source-s2026113267-r01'
PARENT_COMMIT = 'ce1e983252c39cf1febb3ca70b05e0dd9befefb7'
GPUS = parent.GPUS
THRESHOLDS = (-.04, 0., .02, .04, ADVANTAGE)


def load_model(project, dataset, device):
    folder = project / 'runs' / parent.RUN / dataset
    proof = read(folder / 'fit.json')
    required = dict(status='SOURCE_FROZEN', dataset=dataset, architecture='UnifiedRoutedRestorer',
                    code_commit=PARENT_COMMIT, parameters=42071, seed=parent.SEED, advantage=ADVANTAGE,
                    fit_source_u=window_screen.FIT_COUNT, policy_source_u=parent.POLICY_COUNT,
                    steps_mask=parent.STEPS_MASK, steps_guide=parent.STEPS_GUIDE, steps_policy=parent.STEPS_POLICY,
                    source_tx_reads=0, source_v_reads=0, target_reads=0, recognizer_trained=False)
    if any(proof.get(key) != value for key, value in required.items()):
        raise ValueError('Frozen routed checkpoint provenance differs')
    data = torch.load(folder / 'model.pt', map_location=device, weights_only=True)
    if data['proof'] != proof:
        raise ValueError('Frozen weights and source record disagree')
    model = UnifiedRoutedRestorer().to(device)
    model.load_state_dict(data['model'], strict=True)
    return model.eval().requires_grad_(False)


def ranking(scores, raw, candidate):
    beneficial = scores[~raw & candidate]
    harmful = scores[raw & ~candidate]
    order = None
    if len(beneficial) and len(harmful):
        difference = beneficial[:, None] - harmful
        order = float(((difference > 0).float() + .5 * (difference == 0).float()).mean())
    return dict(beneficial=len(beneficial), harmful=len(harmful), good_beats_harm=order)


@torch.no_grad()
def diagnose(model, data):
    features, reference, predictions, _ = data
    correct = predictions == reference[:, None]
    scores = model.ranker(features)
    if not bool(scores.isfinite().all()):
        raise FloatingPointError('Nonfinite frozen utility scores')
    best_score, best = scores.max(dim=1)
    raw = correct[:, 0]

    def summarize(route):
        result = correct.gather(1, route[:, None]).squeeze(1)
        return dict(**metrics.counts(raw, result),
                    route_counts={name: int((route == idx).sum()) for idx, name in enumerate(ROUTES)})

    return dict(
        baseline=parent.readouts(model, data),
        threshold={str(round(value, 2)): summarize(choose_route(scores, value)) for value in THRESHOLDS},
        no_fallback=summarize(best + 1),
        score_range=dict(min=float(best_score.min()), median=float(best_score.median()), max=float(best_score.max())),
        by_branch={name: ranking(score, raw, pred)
                   for name, score, pred in zip(ROUTES[1:], scores.unbind(1), correct[:, 1:].unbind(1), strict=True)},
        top_score_ranking=ranking(best_score, raw, correct.gather(1, (best + 1)[:, None]).squeeze(1)),
    )


@torch.no_grad()
def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered routed-score worker')
    started = time.monotonic()
    source, ids, spawn_paths = window_screen.source_with_spawn_path(rt, dataset)
    _, _, score = parent.partition(np.asarray(ids))
    packets = source_io.packet_arrays(source, score, dataset)
    practical = projection.screening_views(packets, score, dataset, spawn_paths)
    clean = source_io.unit_iq(packets)
    teacher = source_teacher(rt, dataset)
    batch = window_screen.BATCH[dataset]
    model = load_model(Path(rt['project']), dataset, clean.device)
    high = practical['practical_high']
    diagnose(model, parent.profile(model, teacher, clean[:batch], high[:batch], batch))
    print('UNIFIED_ROUTED_SCORE_REAL_SOURCE_SMOKE', dataset, 'PASS', flush=True)
    prepared = time.monotonic()
    views = {name: diagnose(model, parent.profile(model, teacher, clean, observed, batch))
             for name, observed in {'clean': clean, **practical}.items()}
    proof = dict(status='SOURCE_SCREENED', dataset=dataset, packets=len(score), source_role='U_s',
                 code_commit=rt['code_commit'], matched_source_run=parent.RUN, frozen_parent_commit=PARENT_COMMIT,
                 trained_parameters=0, source_tx_reads=0, source_v_reads=0, target_reads=0, passes=False,
                 preparation_seconds=prepared-started, screening_seconds=time.monotonic()-prepared, views=views)
    training.write_atomic(Path(rt['run_root']) / dataset / 'screen.json', proof)
    print('UNIFIED_ROUTED_SCORE_SOURCE_SCREENED', dataset, flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('dataset', choices=tuple(GPUS))
    command = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        command.add_argument('--' + name, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    handlers = {
        'dispatch': partial(window_screen.dispatch, run=RUN, module=MODULE, gpus=GPUS),
        'worker': worker,
        'publish': partial(window_screen.publish, run=RUN, module=MODULE),
    }
    handlers[action](**args)

"""Refit the selected shared complex-direction method on an expanded source-only set."""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import unified_complex_direction_screen as pilot
from experiments.pamf_lora_main import unified_formal_selection as selection


MODULE = 'experiments.pamf_lora_main.unified_best_formal_train'
RUN = '20261201-phase1-unified-best-train-s2026120131-r01'
METHOD = 'complex_direction'
SELECTION_COMMIT = 'f2e7f7983c7e47c59e0f005c3299465940b649d2'
PILOT_COMMIT = '9eba55baf59f8747f7cef42b048245f32f6671e4'
SEED, EXTRA, STEPS = 2026120131, 2560, 1200
GPUS, BATCH = selection.GPUS, selection.BATCH
joint, cache = pilot.gradients.joint, pilot.gradients.fit_cache


def check_selection(project):
    root = project / 'runs' / selection.RUN
    selected = read(root / 'state.json')
    rows = [read(root / dataset / 'selection.json') for dataset in GPUS]
    for dataset, row in zip(GPUS, rows, strict=True):
        expected = dict(dataset=dataset, status='SOURCE_SELECTION_READY', code_commit=SELECTION_COMMIT,
                        source_role='U_s', target_reads=0, source_v_reads=0, source_tx_reads=0,
                        packets=selection.PACKETS, seed=selection.SEED)
        if any(row.get(key) != value for key, value in expected.items()):
            raise ValueError('Unverified common source selection row')
    winner, ranking = selection.evidence_rank(rows)
    if selected != dict(status='COMPLETE', selected=winner, rankings=ranking) or winner != METHOD:
        raise ValueError('Formal method does not match the fixed two-dataset source ranking')


def source_rows(ids, *, history=None):
    fit, previous = selection.used_rows(ids) if history is None else history
    excluded = np.concatenate((previous, fit, selection.partition(ids, used=previous)))
    available = ids[~np.isin(ids, excluded)]
    extra = np.random.default_rng(SEED + 1).choice(available, EXTRA, replace=False)
    return fit, extra


def existing_targets(project, dataset, received, physical_ids):
    folder = project / 'runs' / pilot.RUN / dataset
    proof = read(folder / 'fit.json')
    expected = dict(status='SOURCE_FROZEN', dataset=dataset, fit_source_u=cache.FIT_COUNT,
                    code_commit=PILOT_COMMIT, cached_pairs=cache.RUN, source_tx_reads=0, source_v_reads=0, target_reads=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Unverified frozen pilot source-target provenance')
    payload = torch.load(folder / 'source_targets.pt', map_location='cpu', weights_only=True)
    identity = dict(role='U_s', run=pilot.RUN, fit_cache=cache.RUN, dataset=dataset, code_commit=PILOT_COMMIT)
    if (any(payload.get(key) != value for key, value in identity.items())
            or not torch.equal(payload['ids'], torch.tensor(physical_ids.tolist()))):
        raise ValueError('Pilot source targets and formal fit physical order differ')
    radial, full, weights = payload['radial'], payload['full'], payload['weight']
    if (radial.shape != received.shape or full.shape != received.shape
            or radial.dtype != received.dtype or full.dtype != received.dtype
            or weights.shape != (len(received),) or weights.dtype != torch.float32
            or not all(bool(x.isfinite().all()) for x in (radial, full, weights))):
        raise ValueError('Invalid reusable source target tensor')
    return tuple(x.to(received.device) for x in (radial, full, weights))


def worker(runtime, dataset):
    rt = read(runtime)
    if rt['run_id'] != RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[dataset]):
        raise ValueError('Expected the registered formal source training worker')
    started = time.monotonic()
    project = Path(rt['project'])
    check_selection(project)
    source, ids, spawn = joint.window_screen.source_with_spawn_path(rt, dataset)
    fit, extra = source_rows(np.asarray(ids))
    device = torch.device('cuda')
    clean_old, raw_old, clean_logits_old, raw_logits_old = cache.load_fit(rt, dataset, fit, device)
    radial_old, full_old, weight_old = existing_targets(project, dataset, raw_old, fit)
    torch.manual_seed(SEED)
    model = pilot.UnifiedComplexDirectionRestorer().to(device)
    teacher = joint.source_teacher(rt, dataset)
    batch = BATCH[dataset]
    with torch.no_grad():
        _, raw_smoke = teacher(torch.cat((clean_old[:batch], raw_old[:batch]))).chunk(2)
        torch.testing.assert_close(raw_smoke, raw_logits_old[:batch], rtol=1.e-5, atol=1.e-5)
        if not torch.equal(model(raw_old[:batch]), raw_old[:batch]):
            raise ValueError('Fresh formal model must start at an exact identity')
    pilot.direction_targets(model, teacher, raw_old[:batch], clean_logits_old[:batch].argmax(1))
    print('UNIFIED_BEST_FORMAL_TEACHER_SMOKE', dataset, 'PASS', flush=True)

    reuse_ready = time.monotonic()
    packets = joint.source_io.packet_arrays(source, extra, dataset)
    observations = joint.window_screen.fit_observations(packets, extra, dataset, spawn_imports=spawn)
    clean_new, raw_new = joint.source_io.unit_iq(packets), joint.as_complex(observations)
    torch.cuda.synchronize()
    observations_ready = time.monotonic()
    with torch.no_grad():
        clean_logits, raw_logits = joint.identity.source_references(teacher, clean_new, raw_new, batch)
    radial_new, full_new, weight_new, coverage = pilot.build_targets(model, teacher, raw_new, raw_logits, clean_logits, batch)
    clean, raw = torch.cat((clean_old, clean_new)), torch.cat((raw_old, raw_new))
    coarse = torch.cat((radial_old, radial_new))
    full = torch.cat((full_old, full_new))
    weights = torch.cat((weight_old, weight_new))
    torch.cuda.synchronize()
    fit_start = time.monotonic()

    def loss(indices):
        return pilot.fit_objective(model, raw[indices], clean[indices], coarse[indices], full[indices], weights[indices])

    joint.optimizer.train_steps(model, loss, device, size=len(raw), batch=batch, steps=STEPS, seed=SEED, lr=.0008,
                                label='formal-complex-direction', dataset=dataset)
    torch.cuda.synchronize()
    model.eval().requires_grad_(False)
    proof = dict(status='SOURCE_FROZEN', run_id=RUN, code_commit=rt['code_commit'], dataset=dataset,
                 method=METHOD, architecture=type(model).__name__, initialization='fresh_identity_heads',
                 seed=SEED, steps=STEPS, batch=batch, fit_source_u=len(raw), reused_source_u=len(fit),
                 new_source_u=len(extra), selection=selection.RUN, selection_excluded=True, source_target_ancestor=pilot.RUN,
                 parameters=sum(p.numel() for p in model.parameters()), teacher_in_optimizer=False, source_tx_reads=0,
                 source_v_reads=0, target_reads=0, extra_source_coverage=coverage, cached_preparation_seconds=reuse_ready-started,
                 observation_seconds=observations_ready-reuse_ready, target_seconds=fit_start-observations_ready,
                 training_seconds=time.monotonic()-fit_start, peak_cuda_bytes=torch.cuda.max_memory_allocated())
    folder = Path(rt['run_root']) / dataset
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=model.state_dict()), stream)
    joint.training.write_atomic(folder / 'fit.json', proof)
    print('UNIFIED_BEST_FORMAL_SOURCE_FROZEN', dataset, flush=True)


def load_frozen(project, dataset, device):
    folder = project / 'runs' / RUN / dataset
    proof = read(folder / 'fit.json')
    expected = dict(status='SOURCE_FROZEN', run_id=RUN, dataset=dataset, method=METHOD,
                    architecture=pilot.UnifiedComplexDirectionRestorer.__name__, seed=SEED, steps=STEPS,
                    fit_source_u=cache.FIT_COUNT+EXTRA, selection=selection.RUN, selection_excluded=True,
                    source_tx_reads=0, source_v_reads=0, target_reads=0, teacher_in_optimizer=False)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Invalid same-method formal frozen checkpoint')
    payload = torch.load(folder / 'model.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != proof:
        raise ValueError('Formal frozen checkpoint differs from source proof')
    model = pilot.UnifiedComplexDirectionRestorer().to(device).eval().requires_grad_(False)
    model.load_state_dict(payload['model'], strict=True)
    return model


def dispatch(runtime):
    root = joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    if any(read(root / dataset / 'fit.json')['status'] != 'SOURCE_FROZEN' for dataset in GPUS):
        raise ValueError('Incomplete matched formal source weights')
    joint.training.write_atomic(root / 'state.json', dict(status='SOURCE_FROZEN', method=METHOD, target_reads=0))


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
    publish = partial(joint.window_screen.publish, run=RUN, module=MODULE)
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)

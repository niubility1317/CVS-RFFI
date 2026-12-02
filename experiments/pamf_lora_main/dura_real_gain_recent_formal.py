"""Refit two fixed recent fusion methods and evaluate both on the same seven views."""

import argparse
from copy import deepcopy
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk_run as identity
from experiments.pamf_lora_main import dura_real_gain_stage_echo_run as echo
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_formal as formal
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora': '20261202-phase1-lora-recent-fusion-formal-s2026121401-r01',
        'wisig': '20261202-phase1-wisig-recent-fusion-formal-s2026121409-r01'}
GPUS = {'lora': (3, 6), 'wisig': (7, 2)}
ARMS = {'soft_identity': (identity, identity.base_run.trust.TrustedStageRecovery),
        'r07_echo': (echo, echo.EchoRecalibratedRecovery)}
base = echo.base


def arm_roots(root):
    return tuple(Path(root) / name for name in ARMS)


def fit(rt, index):
    dataset = rt['dataset']
    arm = tuple(ARMS)[index]
    registration, architecture = ARMS[arm]
    scoped = dict(rt, run_root=str(Path(rt['run_root']) / arm))
    kwargs = dict(anchor=echo.stage.registered.projected.ANCHORS[dataset], architecture=architecture,
                  fit_contract=registration.expected)
    if arm == 'soft_identity':
        kwargs.update(prior_learning_rate=identity.base_run.PRIOR_LR,
                      training_endpoints=identity.base_run.training_endpoints,
                      training_readout=identity.objective.training_readout)
    else:
        kwargs.update(smoke_check=echo.check_initial)
    echo.previous.fit(scoped, smoke=True, **kwargs)
    print('RECENT_FORMAL_FIT_SOURCE_SMOKE_PASS', dataset, arm, flush=True)
    if arm == 'soft_identity':
        kwargs['batch_sizes'] = identity.BATCH
    echo.previous.fit(scoped, smoke=False, **kwargs)


def load_fits(rt, inherited):
    dataset = rt['dataset']
    for root, (registration, architecture) in zip(arm_roots(rt['run_root']), ARMS.values(), strict=True):
        proof = read(root / 'fit.json')
        if any(proof.get(k) != v for k, v in registration.expected(dataset).items()):
            raise ValueError(f'Unexpected fixed source refit: {root.name}')
        checkpoint = torch.load(root / 'model.pt', map_location=base.DEVICE, weights_only=True)
        if checkpoint['proof'] != proof:
            raise ValueError(f'Source weights and fit disagree: {root.name}')
        model = architecture(deepcopy(inherited), echo.stage.registered.projected.ANCHORS[dataset])
        model.to(base.DEVICE).eval().requires_grad_(False)
        model.load_state_dict(checkpoint['model'], strict=True)
        yield model


@torch.no_grad()
def predict(rt, shard):
    numerical_policy()
    dataset = rt['dataset']
    roots, gpus = arm_roots(rt['run_root']), GPUS[dataset]
    archive, source, ids, inherited, reader = base.bind_source(rt)
    models = tuple(load_fits(rt, inherited))
    del inherited

    def recover(model, wave):
        native = pair(wave) if dataset == 'wisig' else wave
        restored = model(native, routing=echo.stage.ROUTING)
        if restored.shape != native.shape or restored.dtype != native.dtype or not bool(restored.isfinite().all()):
            raise ValueError('The refit must return finite native IQ')
        return complex_iq(restored) if dataset == 'wisig' else restored

    def decisions(raw):
        wave = archive.joint.as_complex(np.array(raw, copy=True))
        logits = torch.stack([reader(recover(model, wave)) for model in models], dim=1)
        expected = (len(wave), len(models), formal.CLASSES[dataset])
        if logits.shape != expected or not bool(logits.isfinite().all()):
            raise ValueError('Expected both original default-head outputs')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    sample = archive.joint.source_io.packet_arrays(source, ids[:2], dataset)
    if shard == 0:
        from experiments.pamf_lora_main.dura_real_gain_spectral_prior_run import latency

        for model, root in zip(models, roots, strict=True):
            latency(root, dataset, sample[:1], lambda raw: (None, recover(model, raw)), reader)
    batch = formal.source_smoke(decisions, sample, dataset, arms=len(models))
    print('RECENT_FORMAL_PREDICT_SOURCE_SMOKE_PASS', dataset, shard, batch, flush=True)
    evaluate = formal.predict_lora if dataset == 'lora' else formal.predict_wisig
    details = evaluate(rt, decisions, batch, shard, len(gpus), mode_roots=roots)
    for root in roots:
        write(root / f'shard-{shard}-frozen.json',
              dict(status='PREDICTIONS_FROZEN', shard=shard, views=list(formal.VIEWS),
                   target_truth_read=False, batch=batch, peak_cuda_bytes=torch.cuda.max_memory_allocated(), **details))


def run_stage(rt, runtime, name):
    root, gpus = Path(rt['run_root']), GPUS[rt['dataset']]
    workers = []
    for index, gpu in enumerate(gpus):
        env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
        command = [sys.executable, '-u', '-m', __spec__.name, name, str(runtime), str(index)]
        with (root / f'{name}-{index}.log').open('x', encoding='utf8') as log:
            workers.append(subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                            stderr=subprocess.STDOUT))
    write(root / 'state.json', dict(status=name.upper(), pids=[p.pid for p in workers], gpus=list(gpus)), exclusive=False)
    codes = [p.wait() for p in workers]
    if any(codes):
        raise RuntimeError(f'Formal {name} worker failure {codes}. Preserve partial artifacts.')


def dispatch(rt, runtime):
    dataset, root = rt['dataset'], Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        query = ['nvidia-smi', '--query-gpu=index,memory.free', '--format=csv,noheader,nounits']
        free = {int(i): int(mib) for i, mib in (row.split(',') for row in subprocess.check_output(
            query, text=True).splitlines())}
        if any(free[gpu] < 10240 for gpu in GPUS[dataset]):
            raise RuntimeError('One preregistered worker lacks 10240 MiB free VRAM')
        for branch in arm_roots(root):
            branch.mkdir()
            if dataset == 'lora':
                (branch / 'predictions').mkdir()
        run_stage(rt, runtime, 'fit')
        run_stage(rt, runtime, 'predict')
        for branch in arm_roots(root):
            formal.freeze(dict(rt, run_root=str(branch)), workers=len(GPUS[dataset]), source_run=rt['run_id'])
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpus=list(GPUS[dataset]), arms=list(ARMS)), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def require_frozen(lora, wisig):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU-only scorer required')
    for dataset, root, count in (('lora', lora, 30000), ('wisig', wisig, formal.WISIG_COUNT)):
        state = read(root / 'state.json')
        if state['status'] != 'PREDICTIONS_FROZEN' or state['arms'] != list(ARMS):
            raise ValueError('Expected both arms and both sides frozen before truth access')
        for arm in arm_roots(root):
            meta = formal.validate_frozen(arm, count, 'fusion')
            if meta['source_run'] != RUNS[dataset] or meta['target_fitting']:
                raise ValueError('Expected the fixed source-only formal refits')


def score(args):
    if args.action == 'score-lora':
        lora, wisig = args.prediction, args.other_prediction
    else:
        runs = args.project / 'runs'
        lora, wisig = runs / RUNS['lora'], runs / RUNS['wisig']
    require_frozen(lora, wisig)
    args.output.mkdir(exist_ok=False)
    for name, (registration, _) in ARMS.items():
        output = args.output / f'{name}-scores.json'
        if args.action == 'score-lora':
            panel = args.panel_root / registration.RUNS['lora'] / 'readback' / 'panel.json'
            formal.score_lora(lora / name, args.control, args.historical, args.data, output, exclude_panel=panel)
        else:
            formal.score_wisig(args.project, output, candidate_run=f'{RUNS["wisig"]}/{name}',
                               exclude_panels=(registration.RUNS['wisig'],), expected_excluded=1200)
        print('RECENT_FORMAL_INDEPENDENT_SCORE', name, output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'fit', 'predict'):
        command = sub.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name != 'dispatch':
            command.add_argument('index', type=int)
    publish = sub.add_parser('publish')
    for name in ('repo', 'context', 'ssh-config', 'output'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    lora = sub.add_parser('score-lora')
    for name in ('prediction', 'other-prediction', 'output', 'control', 'historical', 'data', 'panel-root'):
        lora.add_argument('--' + name, type=Path, required=True)
    wisig = sub.add_parser('score-wisig')
    for name in ('project', 'output'):
        wisig.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = echo.stage.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset,
                     runner=__spec__.name, runs_by_dataset=RUNS, panel_history=(),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
    elif args.action.startswith('score-'):
        score(args)
    else:
        rt = read(args.runtime)
        dataset = rt['dataset']
        if rt['run_id'] != RUNS[dataset]:
            raise ValueError('Unexpected recent-fusion formal runtime')
        if args.action == 'dispatch':
            dispatch(rt, args.runtime)
        else:
            gpus = GPUS[dataset]
            if not 0 <= args.index < len(gpus) or os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpus[args.index]):
                raise ValueError('Expected the fixed worker assignment')
            (fit if args.action == 'fit' else predict)(rt, args.index)


if __name__ == '__main__':
    main()

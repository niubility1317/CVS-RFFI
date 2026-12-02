"""Isolate what changed between the two source-only R17 training budgets."""

import argparse
from functools import partial
import os
from shutil import copyfileobj
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import monotonic, sleep

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_long as budget
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-r17-budget-stage-s2026122301-r04'
LORA_ARCHIVE = '20261202-phase1-unified-r17-budget-stage-s2026122301-r03'
WISIG_RX_INDEX = 2
MODULE = 'experiments.pamf_lora_main.dura_real_gain_budget_stage_swap'
LONG_COMMIT = 'e0cf68379ada12c700a505a9e5c478b788461439'
DATASETS = ('lora', 'wisig')
RX = {'lora': 'n210_1', 'wisig': '14-7'}
COUNTS = {'lora': 800, 'wisig': 1200}
SEEDS = {'lora': 2026122301, 'wisig': 2026122307}
VIEWS = ('clean', 'practical_low_urban')
CLASSES = budget.formal.CLASSES
BLOCKS = dict(prior_1='original.physical.priors.0.', prior_2='original.physical.priors.1.',
              candidate='original.physical.priors.2.', real_gain_head='conditioner.')
RUNTIME_KEYS = ('project', 'python', 'frozen_sources', 'verified_evaluation_contexts')


def stage_states(short, long):
    if short.keys() != long.keys():
        raise ValueError('The paired budget checkpoints must share the exact architecture')
    blocks = {name: {} for name in BLOCKS}
    for key, value in long.items():
        baseline = short[key]
        if value.shape != baseline.shape or value.dtype != baseline.dtype:
            raise ValueError(f'Checkpoint tensor contract differs at {key}')
        for name, prefix in BLOCKS.items():
            if key.startswith(prefix):
                blocks[name][key] = value
                break
        else:
            if not torch.equal(value, baseline):
                raise ValueError(f'Frozen observation, anchor or calibration differs at {key}')
    if not all(blocks.values()):
        raise ValueError('All four registered trainable groups must be present')
    return blocks


def panel(rt, dataset):
    seed, count = SEEDS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    chosen = dict(run_id=RUN, status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                  count=count, seed=seed, historic_exposure=True)
    if dataset == 'lora':
        chosen['blind_order_indices'] = rng.choice(2000, count, replace=False).tolist()
    else:
        from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        ref = Path(rt['project']) / 'runs' / REFERENCE
        ids = np.load(ref / 'physical_ids.npy', allow_pickle=False)
        rows = rng.choice(receiver_indices(ids, WISIG_RX_INDEX), count, replace=False)
        chosen.update(reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                      receiver_index=WISIG_RX_INDEX)
    return chosen


def bind(rt):
    dataset = rt['dataset']
    # This loads the frozen release and its dependency chain before observation/scoring modules.
    original, source, allowed, inherited, teacher = budget.BASE.bind_source(rt)
    short_proof, short = budget.formal.fit_state(rt)
    long_rt = dict(rt, run_root=str(Path(rt['project']) / 'runs' / budget.RUN / dataset), code_commit=LONG_COMMIT)
    long_proof, long = budget.load_fit(long_rt)
    if short_proof['source_anchor'] != long_proof['source_anchor']:
        raise ValueError('Expected the same legal source anchor in both budget fits')
    model = TrustedStageRecovery(inherited, short_proof['source_anchor']).to(budget.BASE.DEVICE).eval()
    model.load_state_dict(short, strict=True)
    return original, source, allowed, teacher, model, stage_states(short, long)


def validate_predictions(output, dataset):
    count, classes = COUNTS[dataset], CLASSES[dataset]
    if set(output) != {f'{view}__{name}' for view in VIEWS for name in BLOCKS}:
        raise ValueError('Both pilot views must contain all four fixed stage interventions')
    if any(a.shape != (count,) or a.dtype != np.int16 or ((a < 0) | (a >= classes)).any()
           for a in output.values()):
        raise ValueError('Invalid or incomplete frozen stage decision vector')


def target_batches(rt, fixed, batch):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as observations

    if fixed['dataset'] == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf

        return observations.lora_observations(rt, fixed, w24_joint_pamf, batch_size=batch)
    return ((view, (iq[i:i + batch] for i in range(0, len(iq), batch)))
            for view, iq in observations.wisig_observations(rt, fixed))


@torch.no_grad()
def predict(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('A single registered physical CUDA device is required')
    numerical_policy()
    root = Path(rt['run_root']) / dataset
    side = dict(rt, dataset=dataset)
    original, source, allowed, teacher, model, alternatives = bind(side)

    def classify(raw, names=tuple(BLOCKS)):
        wave = original.joint.as_complex(np.array(raw, copy=True))
        native = pair(wave) if dataset == 'wisig' else wave
        decisions = []
        for name in names:
            restored = torch.func.functional_call(model, alternatives[name], (native,))
            if restored.shape != native.shape or restored.dtype != native.dtype or not bool(restored.isfinite().all()):
                raise ValueError('The stage intervention must preserve finite native IQ')
            logits = teacher(complex_iq(restored) if dataset == 'wisig' else restored)
            if logits.shape != (len(native), CLASSES[dataset]) or not bool(logits.isfinite().all()):
                raise ValueError('Invalid frozen default-head logits')
            decisions.append(np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy())
        return tuple(decisions)

    sample = original.joint.source_io.packet_arrays(source, allowed[:2], dataset)
    if any(pred.shape != (2,) for pred in classify(sample)):
        raise ValueError('Expected real no-query prediction for every registered stage arm')
    isolate = partial(classify, names=('candidate',))
    batch = budget.formal.source_smoke(lambda iq: isolate(iq)[0], sample, dataset)
    single = sample[:1]
    for _ in range(5):
        isolate(single)
    timing = []
    for _ in range(12):
        torch.cuda.synchronize()
        start = monotonic()
        isolate(single)
        torch.cuda.synchronize()
        timing.append(1000 * (monotonic() - start))
    write(root / 'source-b1.json', dict(median_ms=float(np.median(timing)), p95_ms=float(np.quantile(timing, .95)),
                                       parameters=sum(p.numel() for p in model.parameters()), batch=batch,
                                       candidate='terminal prior substituted; IQ to frozen default head'))
    print('BUDGET_STAGE_REAL_SOURCE_SMOKE_PASS', dataset, batch, flush=True)

    fixed = panel(rt, dataset)
    write(root / 'panel.json', fixed)
    output = {}
    for view, batches in target_batches(side, fixed, batch):
        columns = zip(*(classify(raw) for raw in batches), strict=True)
        for name, chunks in zip(BLOCKS, columns, strict=True):
            output[f'{view}__{name}'] = np.concatenate(chunks)
        print('BUDGET_STAGE_VIEW', dataset, view, COUNTS[dataset], flush=True)
    validate_predictions(output, dataset)
    with (root / 'predictions.npz').open('xb') as stream:
        np.savez_compressed(stream, **output)
    write(root / 'screen-frozen.json', dict(run_id=RUN, status='PREDICTIONS_FROZEN', dataset=dataset,
                                           count=COUNTS[dataset], views=list(VIEWS), arms=list(BLOCKS),
                                           target_truth_read=False, target_fitting=False))


def carry_lora(source, destination):
    frozen(source, 'lora')
    for name in ('screen-frozen.json', 'panel.json', 'predictions.npz', 'source-b1.json'):
        with (source / name).open('rb') as src, (destination / name).open('xb') as dst:
            copyfileobj(src, dst)


def dispatch(rt, runtime, *, verify=None, reuse_lora=True, lora_readback=None):
    root = Path(rt['run_root'])
    run_id, runner = rt['run_id'], rt['runner']
    verify = frozen if verify is None else verify
    root.mkdir(exist_ok=False)
    for dataset in DATASETS:
        (root / dataset).mkdir()
    pending = ['wisig'] if reuse_lora else list(DATASETS)
    active, assigned, finished = {}, {}, []
    state_path = root / 'state.json'
    failure = {}
    try:
        if reuse_lora:
            if lora_readback is None:
                carry_lora(Path(rt['project']) / 'runs' / LORA_ARCHIVE / 'lora', root / 'lora')
            else:
                lora_readback(rt, root / 'lora')
            finished.append('lora')
        while pending or active:
            for dataset, child in list(active.items()):
                code = child.poll()
                if code is None:
                    continue
                del active[dataset]
                if code:
                    failure[dataset] = code
                else:
                    verify(root / dataset, dataset)
                    finished.append(dataset)
            if failure and not active:
                raise RuntimeError(f'Pilot runtime failure {failure}; retained all partial evidence')
            if pending and not failure:
                inventory = budget.inventory_query('gpu', 'index,uuid,memory.free')
                contexts = budget.inventory_query('compute-apps', 'gpu_uuid,pid')
                contexts = budget.training_contexts(inventory, contexts, rt.get('verified_evaluation_contexts', {}))
                devices = budget.eligible_devices(inventory, contexts, {assigned[d] for d in active})
                for dataset, gpu in zip(list(pending), devices):
                    cmd = (sys.executable, '-u', '-m', runner, 'worker', str(runtime), dataset, str(gpu))
                    env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
                    with (root / f'{dataset}.log').open('x', encoding='utf-8') as log:
                        active[dataset] = subprocess.Popen(cmd, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                                           stderr=subprocess.STDOUT)
                    pending.remove(dataset)
                    assigned[dataset] = gpu
            if pending or active:
                budget.record_state(state_path, dict(run_id=run_id, status='RUNNING' if active else 'WAIT_ELIGIBLE_GPU',
                    pending=pending, complete=finished, assigned=assigned, failures=failure,
                    workers={d: dict(pid=p.pid, gpu=assigned[d]) for d, p in active.items()}))
                sleep(15)
        budget.record_state(state_path, dict(run_id=run_id, status='PREDICTIONS_FROZEN', assigned=assigned,
                                             complete=finished, workers={}, target_truth_read=False))
    except Exception as error:
        budget.record_state(state_path, dict(run_id=run_id, status='FAILED', error=str(error), failures=failure,
                                             complete=finished, assigned=assigned))
        raise


def frozen(root, dataset):
    mark = read(root / 'screen-frozen.json')
    fixed = read(root / 'panel.json')
    key = dict(run_id=LORA_ARCHIVE if dataset == 'lora' else RUN, dataset=dataset, count=COUNTS[dataset])
    if any(mark.get(k) != v or fixed.get(k) != v for k, v in key.items()):
        raise ValueError('The frozen predictions and panel must belong to the registered run')
    if (mark.get('status'), mark.get('target_truth_read'), mark.get('target_fitting'), mark.get('views'), mark.get('arms')) != (
            'PREDICTIONS_FROZEN', False, False, list(VIEWS), list(BLOCKS)):
        raise ValueError('Both truth-blind views and all stage predictions must be frozen')
    if (fixed.get('status'), fixed.get('receiver'), fixed.get('seed')) != ('FIXED_BEFORE_PREDICTION', RX[dataset], SEEDS[dataset]):
        raise ValueError('The independent scoring panel differs from preregistration')
    if dataset == 'wisig' and fixed.get('receiver_index') != WISIG_RX_INDEX:
        raise ValueError('WiSig numeric receiver identity differs from the recorded Full split')
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        output = {name: archive[name] for name in archive.files}
    validate_predictions(output, dataset)
    return fixed, {name: {v: output[f'{v}__{name}'] for v in VIEWS} for name in BLOCKS}


def archived(root, dataset, fixed, training_run, *, views=VIEWS):
    full_count = 30000 if dataset == 'lora' else 168000
    proof = budget.formal.validate_frozen(root, full_count, 'fusion')
    if proof.get('source_run') != training_run:
        raise ValueError('Wrong fixed budget formal archive')
    width = CLASSES[dataset]
    if dataset == 'lora':
        if proof.get('receivers') != list(budget.formal.TARGET) or proof.get('per_receiver') != 2000:
            raise ValueError('Original LoRa receiver or blind physical order differs')
        rows = fixed['blind_order_indices']
        receiver = fixed['receiver']
        return {v: budget.formal.load_vector(root / 'predictions' / f'{receiver}__{v}__fusion.npy', 2000, width)[rows]
                for v in views}
    ids = np.load(root / 'physical_ids.npy', allow_pickle=False)
    rows = fixed['reference_indices']
    if ids.shape != (full_count,) or ids[rows].tolist() != fixed['physical_ids']:
        raise ValueError('Original WiSig physical order differs')
    return {v: budget.formal.load_vector(root / f'{v}.prediction.npy', full_count, width)[rows] for v in views}


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    result = scoring.finish(dataset, predictions, labels, receiver=receiver, seed=seed)
    data = {}
    for view in VIEWS:
        short = predictions['short_1200'][view] == labels
        long = predictions['long_4800'][view] == labels
        harm, repair = short & ~long, ~short & long
        blocks = {name: predictions[name][view] == labels for name in BLOCKS}
        any_wrong = np.logical_or.reduce([~values for values in blocks.values()])
        any_right = np.logical_or.reduce(list(blocks.values()))
        strong = 'real_gain' if dataset == 'lora' else 'dura'
        data[view] = dict(long_harmed=int(harm.sum()), long_repaired=int(repair.sum()),
                          harm_reproduced_by_any=int((harm & any_wrong).sum()),
                          repair_reproduced_by_any=int((repair & any_right).sum()),
                          interventions={name: dict(harm_reproduced=int((harm & ~correct).sum()),
                            repair_reproduced=int((repair & correct).sum()),
                            vs_short=scoring.paired(predictions[name][view], predictions['short_1200'][view], labels, seed),
                            vs_strong=scoring.paired(predictions[name][view], predictions[strong][view], labels, seed))
                            for name, correct in blocks.items()})
    result['run_id'] = RUN
    result['stage_attribution'] = data
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Independent CPU-only scoring is required')
    paths = {args.dataset: args.screen, ('wisig' if args.dataset == 'lora' else 'lora'): args.other_screen}
    matrices = {d: frozen(paths[d], d) for d in DATASETS}
    fixed, values = matrices[args.dataset]
    values['short_1200'] = archived(args.short, args.dataset, fixed, budget.short.RUNS[args.dataset])
    values['long_4800'] = archived(args.long, args.dataset, fixed, budget.RUN)
    candidate = values.pop('candidate')
    if args.dataset == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=values, summarize=summarize)
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=values, summarize=summarize,
                                     verify_receiver=True)
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {k: context[k] for k in RUNTIME_KEYS if k in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / LORA_ARCHIVE / 'lora', runs / REFERENCE,
                    releases / (budget.BASE.FORMAL_PARENT + '-release')]
    for dataset in DATASETS:
        dependencies += [runs / budget.short.RUNS[dataset], runs / budget.RUN / dataset,
                         runs / budget.BASE.PARENT / dataset, runs / budget.BASE.CACHE / dataset]
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), release_root=str(releases / (RUN+'-release')),
              run_root=str(runs / RUN), native_target_root=str(target), external_releases=list(map(str,dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    worker = sub.add_parser('worker')
    worker.add_argument('runtime', type=Path)
    worker.add_argument('dataset', choices=DATASETS)
    worker.add_argument('gpu', type=int, choices=budget.GPU_PRIORITY)
    upload = sub.add_parser('publish')
    for key in ('repo', 'output', 'context', 'ssh-config'):
        upload.add_argument('--'+key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=DATASETS, required=True)
    for key in ('screen','other-screen','short','long','output','project','dataset-root','control-root','historical-root'):
        audit.add_argument('--'+key, type=Path, required=key in ('screen','other-screen','short','long','output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'),rt.get('runner')) != (RUN,MODULE):
            raise ValueError('Unexpected pilot runtime identity')
        if args.action == 'dispatch':
            dispatch(rt, args.runtime)
        else:
            predict(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()

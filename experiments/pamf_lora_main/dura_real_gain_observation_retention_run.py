"""Fit group and clean protection around the frozen two-stage prior method."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_observation_increment_run as previous
from experiments.pamf_lora_main.dura_real_gain_observation_retention import ProtectedObservationIncrement, stage_retention
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-stage-retention-s2026122471-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_observation_retention_run'
PARENT_COMMIT = '89aa9579ac96c1906fc08f4502f90e5dca22d96b'
swap = previous.swap
terminal = previous.previous
RX, VIEWS = previous.RX, previous.VIEWS
COUNTS = {'lora': 400, 'wisig': 1200}
SEEDS = {'lora': 2026122471, 'wisig': 2026122479}
EXCLUSIONS = {'lora': [terminal.RUN, previous.RUN], 'wisig': [swap.RUN, terminal.RUN, previous.RUN]}
ARMS = (*previous.ARMS, 'increment_parent')
STEPS = 1120
PER_GROUP, SOURCE_RESERVE = 224, 32
FIT_LR = .00035


def panel(rt, dataset):
    seed, count = SEEDS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    root = Path(rt['project']) / 'runs'
    first, _ = terminal.frozen(root / terminal.RUN / dataset, dataset)
    recent, _ = previous.frozen(root / previous.RUN / dataset, dataset)
    fixed = dict(run_id=RUN, status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                 count=count, seed=seed, historic_exposure=True, excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        used = np.concatenate([p['blind_order_indices'] for p in (first, recent)])
        available = np.setdiff1d(np.arange(2000), used)
        if len(available) != count:
            raise ValueError('Expected all remaining n210_3 rows after the disjoint earlier screens')
        return dict(fixed, blind_order_indices=rng.permutation(available).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    earlier, _ = swap.frozen(root / swap.RUN / dataset, dataset)
    ids = np.load(root / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    for item in (earlier, first, recent):
        if ids[item['reference_indices']].tolist() != item['physical_ids']:
            raise ValueError('Previous WiSig screen IDs must match the same physical order')
    used = np.concatenate([p['reference_indices'] for p in (earlier, first, recent)])
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 20400:
        raise ValueError('Expected the complement of three disjoint 14-7 panels')
    rows = rng.choice(available, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(), receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(previous.fit_identity(dataset), run_id=RUN, seed=SEEDS[dataset], steps=STEPS,
                initialization=previous.RUN, initialization_code_commit=PARENT_COMMIT)


def load_parent(rt, dataset):
    project = Path(rt['project'])
    metadata = read(project / 'releases' / (previous.RUN + '-release') / 'runtime.json')
    if (metadata.get('run_id'), metadata.get('code_commit')) != (previous.RUN, PARENT_COMMIT):
        raise ValueError('Expected the approved observation-increment source release')
    folder = project / 'runs' / previous.RUN / dataset
    source = read(folder / 'fit.json')
    expected = dict(previous.fit_identity(dataset), status='FIT_FROZEN', selection='fixed final source step')
    if any(source.get(key) != value for key, value in expected.items()):
        raise ValueError('Only the fixed source-final 960-step priors may initialize the new source fit')
    return torch.load(folder / 'priors.pt', weights_only=True, map_location=swap.budget.BASE.DEVICE)


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the assigned physical GPU')
    numerical_policy()
    torch.manual_seed(SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, weights = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(weights, strict=True)
    short.requires_grad_(False)
    del weights, inherited
    model = ProtectedObservationIncrement(short).to(device).eval()
    parent = load_parent(rt, dataset)
    budget = previous.SourceBudget(SEEDS[dataset], STEPS, previous.BATCH[dataset], PER_GROUP, SOURCE_RESERVE, FIT_LR)
    raw_path = root / 'raw-mix.pt'
    previous.fit(rt, root, model, short, teacher, allowed, budget=budget, warm_start=parent, extra_loss=stage_retention,
                 extra_checkpoint=(raw_path, model.raw_mix), fit_contract=fit_identity)
    reference = previous.ObservationIncrement(short).to(device).eval().requires_grad_(False)
    reference.priors.load_state_dict(parent, strict=True)
    model.raw_mix.load_state_dict(torch.load(raw_path, weights_only=True, map_location=device), strict=True)
    del short, parent
    previous.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                     arm_names=ARMS, reference=reference)


def frozen(root, dataset):
    return previous.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                           fit_contract=fit_identity, excluded_panels=EXCLUSIONS)


def summarize(dataset, predictions, labels, *, receiver, seed):
    result = previous.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
    for view, groups in result['tx_accuracy'].items():
        for index, group in groups.items():
            rows = labels == int(index)
            group['parent_correct'] = int((rows & (predictions['increment_parent'][view] == labels)).sum())
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Expected independent CPU scoring and an unused output')
    dataset = args.dataset
    fixed, arms = frozen(args.screen, dataset)
    frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora')
    arms['short_1200'] = swap.archived(args.short, dataset, fixed, swap.budget.short.RUNS[dataset], views=VIEWS[dataset])
    candidate = arms.pop('candidate')
    if dataset == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize)
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=VIEWS[dataset])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as caches

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / previous.RUN, releases / (previous.RUN + '-release'), runs / terminal.RUN,
                    runs / swap.RUN / 'wisig', runs / REFERENCE, target,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release')]
    for dataset in swap.DATASETS:
        dependencies.extend((runs / swap.budget.short.RUNS[dataset], runs / swap.budget.BASE.PARENT / dataset,
                             runs / swap.budget.BASE.CACHE / dataset, runs / caches[dataset]))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(args.repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + '-release')), native_target_root=str(target),
              external_releases=list(map(str, dependencies)))
    release(args.repo, args.output, rt, args.ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    w = sub.add_parser('worker')
    w.add_argument('runtime', type=Path)
    w.add_argument('dataset', choices=swap.DATASETS)
    w.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    upload = sub.add_parser('publish')
    for key in ('repo','output','context','ssh-config'):
        upload.add_argument('--'+key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen','other-screen','short','output','project','dataset-root','control-root','historical-root'):
        audit.add_argument('--'+key, type=Path, required=key in ('screen','other-screen','short','output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong group and clean protection runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()

"""Fit bounded R07 changes and two native priors, then evaluate a fixed ablation."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_observation_retention_run as retention
from experiments.pamf_lora_main.dura_real_gain_observation_action import ActionRefinedIncrement, paired_observation_loss
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-joint-observation-action-s2026122501-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_observation_action_run'
PRIORITY_RX = '20261202-phase1-unified-practical-priority-rx-s2026122161-r01'
PRIORITY_COMMIT = 'ca067db535af9ae8d36031c4408d2a1e65785df5'
core, swap = retention.previous, retention.swap
RX = dict(lora='pluto_2', wisig=retention.RX['wisig'])
COUNTS, VIEWS = swap.COUNTS, core.VIEWS
SEEDS = {'lora': 2026122501, 'wisig': 2026122509}
EXCLUSIONS = {'lora': [PRIORITY_RX], 'wisig': [*retention.EXCLUSIONS['wisig'], retention.RUN]}
ARMS = (*retention.ARMS, 'r07_correction_disabled')
STEPS, PER_GROUP, RESERVE, LR = 960, 192, 32, .00045


def panel(rt, dataset):
    seed, count = SEEDS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    runs = Path(rt['project']) / 'runs'
    fixed = dict(run_id=RUN, status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RX[dataset],
                 count=count, seed=seed, historic_exposure=True, excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        prior = runs / PRIORITY_RX / 'lora'
        marker = read(prior / 'predictions-frozen.json')
        if (marker.get('status'), marker.get('code_commit'), marker.get('truth_read')) != (
                'PRIORITY_RX_PREDICTIONS_FROZEN', PRIORITY_COMMIT, False) or RX[dataset] not in marker['members']:
            raise ValueError('Expected the previous fixed LoRa priority-receiver matrix')
        used = np.load(prior / RX[dataset] / 'positions.npy', allow_pickle=False)
        available = np.setdiff1d(np.arange(2000), used)
        if used.shape != (480,) or len(available) != 1520:
            raise ValueError('Expected the 1,520 unused Pluto-2 physical positions')
        return dict(fixed, blind_order_indices=rng.choice(available, count, replace=False).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    recorded = ((swap.RUN, swap.frozen), (retention.terminal.RUN, retention.terminal.frozen),
                (core.RUN, core.frozen), (retention.RUN, retention.frozen))
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    excluded = []
    for name, freeze in recorded:
        old, _ = freeze(runs / name / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('Previously frozen WiSig rows must match the current physical IDs')
        excluded.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), excluded)
    if len(available) != 19200:
        raise ValueError('Expected the complement of the four earlier WiSig diagnostics')
    rows = rng.choice(available, count, replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(), receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=SEEDS[dataset], steps=STEPS,
                initialization=core.RUN, initialization_code_commit=retention.PARENT_COMMIT,
                learned_source_action=True)


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected a single registered physical GPU')
    numerical_policy()
    torch.manual_seed(SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, state = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(state, strict=True)
    short.requires_grad_(False)
    del state, inherited
    model = ActionRefinedIncrement(short).to(device).eval()
    initialized = retention.load_parent(rt, dataset)
    budget = core.SourceBudget(SEEDS[dataset], STEPS, core.BATCH[dataset], PER_GROUP, RESERVE, LR)
    action_path = root / 'action-correction.pt'
    core.fit(rt, root, model, short, teacher, allowed, budget=budget, warm_start=initialized,
             observation_loss=paired_observation_loss, extra_checkpoint=(action_path, model.action_correction),
             fit_contract=fit_identity)
    parent = core.ObservationIncrement(short).to(device).eval().requires_grad_(False)
    parent.priors.load_state_dict(initialized, strict=True)
    model.action_correction.load_state_dict(torch.load(action_path, weights_only=True, map_location=device), strict=True)
    del short, initialized
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, reference=parent, ablation=core.ObservationIncrement.refine)


def frozen(root, dataset):
    return core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                       fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX)


def summarize(dataset, predictions, labels, *, receiver, seed):
    result = retention.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
    for v, entries in result['tx_accuracy'].items():
        unchanged = predictions['r07_correction_disabled'][v] == labels
        for group, counts in entries.items():
            counts['action_disabled_correct'] = int((unchanged & (labels == int(group))).sum())
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scorer requires an unused output')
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
    dependencies = [runs / core.RUN, releases / (core.RUN + '-release'), runs / retention.RUN,
                    runs / retention.terminal.RUN, runs / swap.RUN / 'wisig', runs / REFERENCE, target,
                    runs / PRIORITY_RX / 'lora' / RX['lora'] / 'positions.npy',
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
    for key in ('repo', 'output', 'context', 'ssh-config'):
        upload.add_argument('--'+key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen', 'other-screen', 'short', 'output', 'project', 'dataset-root', 'control-root', 'historical-root'):
        audit.add_argument('--'+key, type=Path, required=key in ('screen', 'other-screen', 'short', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong joint observation-action runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()

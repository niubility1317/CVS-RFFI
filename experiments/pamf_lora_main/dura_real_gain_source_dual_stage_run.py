"""Fit both DURA priors from scratch and score the frozen native outputs."""

import argparse
import os
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_continuation_run as previous
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as coverage
from experiments.pamf_lora_main.dura_real_gain_observation_increment import ObservationIncrement
from experiments.pamf_lora_main.dura_real_gain_source_dual_stage import SourceDualStage, difficult_pair_loss
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-source-dual-stage-s2026122651-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_source_dual_stage_run'
core, swap, joint = previous.core, previous.swap, previous.joint
VIEWS, RX = previous.VIEWS, previous.RX
COUNTS = dict(lora=720, wisig=1200)
SEEDS = dict(lora=2026122651, wisig=2026122659)
WISIG_HISTORY = (*previous.WISIG_HISTORY, previous)
EXCLUSIONS = dict(lora=[joint.PRIORITY_RX, previous.RUN], wisig=[entry.RUN for entry in WISIG_HISTORY])
ARMS = ('first', 'candidate', 'observation_anchor', 'without_spectral_edit', 'fixed_variance', 'increment_parent')
STEPS, RESERVE, LR = 2400, 32, .00055
BATCH = dict(lora=4, wisig=24)


def panel(rt, dataset):
    rng = np.random.default_rng(SEEDS[dataset])
    runs = Path(rt['project']) / 'runs'
    fixed = dict(run_id=RUN, dataset=dataset, receiver=RX[dataset], count=COUNTS[dataset],
                 seed=SEEDS[dataset], status='FIXED_BEFORE_PREDICTION', historic_exposure=True,
                 excluded_panels=EXCLUSIONS[dataset])
    if dataset == 'lora':
        priority = runs / joint.PRIORITY_RX / 'lora'
        marker = read(priority / 'predictions-frozen.json')
        if (marker.get('status'), marker.get('code_commit'), marker.get('truth_read')) != (
                'PRIORITY_RX_PREDICTIONS_FROZEN', joint.PRIORITY_COMMIT, False) or RX[dataset] not in marker['members']:
            raise ValueError('Expected the first frozen RTL-4 screening panel')
        first = np.load(priority / RX[dataset] / 'positions.npy', allow_pickle=False)
        last, _ = previous.frozen(runs / previous.RUN / dataset, dataset)
        used = np.concatenate((first, last['blind_order_indices']))
        available = np.setdiff1d(np.arange(2000), used)
        if first.shape != (480,) or len(available) != COUNTS[dataset]:
            raise ValueError('Expected all 720 RTL-4 packets outside the two earlier panels')
        return dict(fixed, blind_order_indices=rng.permutation(available).tolist())

    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    used = []
    for entry in WISIG_HISTORY:
        old, _ = entry.frozen(runs / entry.RUN / dataset, dataset)
        rows = old['reference_indices']
        if ids[rows].tolist() != old['physical_ids']:
            raise ValueError('Earlier WiSig panel ordering differs')
        used.extend(rows)
    available = np.setdiff1d(receiver_indices(ids, swap.WISIG_RX_INDEX), used)
    if len(available) != 15600:
        raise ValueError('Expected the complement of the seven existing disjoint WiSig screens')
    rows = rng.choice(available, COUNTS[dataset], replace=False)
    return dict(fixed, reference_indices=rows.tolist(), physical_ids=ids[rows].tolist(),
                receiver_index=swap.WISIG_RX_INDEX)


def fit_identity(dataset):
    return dict(core.fit_identity(dataset), run_id=RUN, seed=SEEDS[dataset], steps=STEPS,
                source_prior_initialization='fresh_both_stages', legacy_dura_weights_reads=0,
                cached_source_per_group=coverage.PER_SESSION[dataset], cached_source_groups=coverage.SESSION_COUNTS[dataset])


def comparison(model, context, action):
    stages = model.refine(context, action)
    return (*stages, model.refine(context, action, spectral=False)[1],
            model.refine(context, action, calibrate_variance=False)[1])


def target_batches(rt, fixed, batch):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import lora_observations, wisig_observations

    if fixed['dataset'] == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf
        return lora_observations(rt, fixed, w24_joint_pamf, batch_size=batch, views=VIEWS['lora'])
    return ((view, (iq[i:i+batch] for i in range(0, len(iq), batch)))
            for view, iq in wisig_observations(rt, fixed, views=VIEWS['wisig']))


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one registered physical GPU')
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
    model = SourceDualStage(short).to(device).eval()
    del weights, inherited
    budget = core.SourceBudget(SEEDS[dataset], STEPS, BATCH[dataset], coverage.PER_SESSION[dataset], RESERVE, LR)
    core.fit(rt, root, model, short, teacher, allowed, budget=budget, extra_loss=difficult_pair_loss,
             fit_contract=fit_identity, cache_on_cpu=dataset == 'lora', smoke_atol=3e-6)
    parent = ObservationIncrement(short).to(device).eval().requires_grad_(False)
    parent.priors.load_state_dict(joint.retention.load_parent(rt, dataset), strict=True)
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=COUNTS,
                 arm_names=ARMS, reference=parent, views=VIEWS, target_loader=target_batches, arm_readouts=comparison)


def frozen(root, dataset):
    return core.frozen(root, dataset, run_id=RUN, counts=COUNTS, arm_names=ARMS, seeds=SEEDS,
                       fit_contract=fit_identity, excluded_panels=EXCLUSIONS, receivers=RX, views=VIEWS)


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import paired

    result = previous.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
    result['first_vs_observation'] = {view: paired(predictions['first'][view], predictions['observation_anchor'][view],
                                                   labels, seed) for view in VIEWS[dataset]}
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring and a new output are required')
    side = args.dataset
    fixed, arms = frozen(args.screen, side)
    frozen(args.other_screen, 'wisig' if side == 'lora' else 'lora')
    candidate = arms.pop('candidate')
    arms['short_1200'] = swap.archived(args.short, side, fixed, swap.budget.short.RUNS[side], views=VIEWS[side])
    if side == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize, views=VIEWS[side])
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=VIEWS[side])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [releases / (core.RUN + '-release'), runs / REFERENCE, target,
                    releases / (swap.budget.BASE.FORMAL_PARENT + '-release'), runs / previous.RUN / 'lora',
                    runs / joint.PRIORITY_RX / 'lora' / RX['lora'] / 'positions.npy']
    dependencies.extend(runs / entry.RUN / 'wisig' for entry in WISIG_HISTORY)
    for side in swap.DATASETS:
        dependencies.extend((runs / core.RUN / side, runs / swap.budget.short.RUNS[side],
                             runs / swap.budget.BASE.PARENT / side, runs / swap.budget.BASE.CACHE / side,
                             runs / coverage.RUNS[side]))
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
        upload.add_argument('--' + key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen', 'other-screen', 'short', 'output', 'project', 'dataset-root', 'control-root', 'historical-root'):
        audit.add_argument('--' + key, type=Path, required=key in ('screen', 'other-screen', 'short', 'output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong fresh two-stage DURA runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()

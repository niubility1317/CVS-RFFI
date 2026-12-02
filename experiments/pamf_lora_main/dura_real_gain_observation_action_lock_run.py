"""Separate the effects of the learned R07 action and the two prior weights."""

import argparse
import os
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_observation_action_run as joint
from experiments.pamf_lora_main.dura_real_gain_observation_action import ActionRefinedIncrement, paired_observation_loss
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261202-phase1-unified-r17-action-locked-prior-s2026122531-r01'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_observation_action_lock_run'
JOINT_COMMIT = 'febf800805513e2f718294b9be4816a61715f6d9'
core, swap = joint.core, joint.swap
ARMS = (*core.ARMS, 'joint_action_original_priors')


def panel(rt, dataset):
    root = Path(rt['project']) / 'runs' / joint.RUN / dataset
    fixed, _ = joint.frozen(root, dataset)
    return dict(fixed, run_id=RUN, inherited_panel=joint.RUN)


def fit_identity(dataset):
    return dict(joint.fit_identity(dataset), run_id=RUN, locked_priors=True)


def load_joint_action(rt, dataset):
    project = Path(rt['project'])
    meta = read(project / 'releases' / (joint.RUN + '-release') / 'runtime.json')
    if (meta.get('run_id'), meta.get('code_commit')) != (joint.RUN, JOINT_COMMIT):
        raise ValueError('Expected the exact prior joint-action release')
    root = project / 'runs' / joint.RUN / dataset
    fit = read(root / 'fit.json')
    expected = dict(joint.fit_identity(dataset), status='FIT_FROZEN', selection='fixed final source step')
    if any(fit.get(k) != v for k, v in expected.items()):
        raise ValueError('Expected the fixed, source-only joint R07 checkpoint')
    return torch.load(root / 'action-correction.pt', map_location=swap.budget.BASE.DEVICE, weights_only=True)


def worker(rt, dataset, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected one registered physical device')
    numerical_policy()
    torch.manual_seed(joint.SEEDS[dataset])
    rt = dict(rt, dataset=dataset)
    root = Path(rt['run_root']) / dataset
    original, source, allowed, inherited, teacher = swap.budget.BASE.bind_source(rt)
    proof, state = swap.budget.formal.fit_state(rt)
    device = swap.budget.BASE.DEVICE
    short = TrustedStageRecovery(inherited, proof['source_anchor']).to(device).eval()
    short.load_state_dict(state, strict=True)
    short.requires_grad_(False)
    del inherited, state
    model = ActionRefinedIncrement(short).to(device).eval()
    fixed_priors = joint.retention.load_parent(rt, dataset)
    budget = core.SourceBudget(joint.SEEDS[dataset], joint.STEPS, core.BATCH[dataset], joint.PER_GROUP,
                               joint.RESERVE, joint.LR)
    action_path = root / 'action-correction.pt'
    core.fit(rt, root, model, short, teacher, allowed, budget=budget, warm_start=fixed_priors, lock_priors=True,
             observation_loss=paired_observation_loss, extra_checkpoint=(action_path, model.action_correction),
             fit_contract=fit_identity)

    crossed = ActionRefinedIncrement(short).to(device).eval().requires_grad_(False)
    crossed.priors.load_state_dict(fixed_priors, strict=True)
    crossed.action_correction.load_state_dict(load_joint_action(rt, dataset), strict=True)
    model.action_correction.load_state_dict(torch.load(action_path, map_location=device, weights_only=True), strict=True)
    del short, fixed_priors
    core.predict(rt, root, model, original, source, teacher, allowed, panel_builder=panel, counts=joint.COUNTS,
                 arm_names=ARMS, reference=crossed)


def frozen(root, dataset):
    return core.frozen(root, dataset, run_id=RUN, counts=joint.COUNTS, arm_names=ARMS, seeds=joint.SEEDS,
                       fit_contract=fit_identity, excluded_panels=joint.EXCLUSIONS, receivers=joint.RX)


def summarize(dataset, predictions, labels, *, receiver, seed):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scorer

    result = joint.summarize(dataset, predictions, labels, receiver=receiver, seed=seed)
    result['run_id'] = RUN
    factorial = {
        'joint_action_given_original_priors': ('joint_action_original_priors', 'increment_parent'),
        'joint_action_given_joint_priors': ('unlocked_joint_fit', 'r07_correction_disabled'),
        'joint_priors_given_original_action': ('r07_correction_disabled', 'increment_parent'),
        'joint_priors_given_joint_action': ('unlocked_joint_fit', 'joint_action_original_priors'),
        'locking_priors_during_training': ('candidate', 'unlocked_joint_fit'),
    }
    result['factorial_by_view'] = {v: {name: scorer.paired(predictions[a][v], predictions[b][v], labels, seed)
                                        for name, (a, b) in factorial.items()} for v in joint.VIEWS[dataset]}
    return result


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_inherited_score as scoring

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scorer requires an unused output')
    dataset = args.dataset
    fixed, arms = frozen(args.screen, dataset)
    frozen(args.other_screen, 'wisig' if dataset == 'lora' else 'lora')
    previous, previous_arms = joint.frozen(args.previous, dataset)
    if dict(previous, run_id=RUN, inherited_panel=joint.RUN) != fixed:
        raise ValueError('The cross-arm physical packet order differs')
    arms.update(unlocked_joint_fit=previous_arms['candidate'], increment_parent=previous_arms['increment_parent'],
                r07_correction_disabled=previous_arms['r07_correction_disabled'])
    arms['short_1200'] = swap.archived(args.short, dataset, fixed, swap.budget.short.RUNS[dataset],
                                      views=joint.VIEWS[dataset])
    candidate = arms.pop('candidate')
    if dataset == 'lora':
        result = scoring.score_lora(args, fixed, candidate, additional=arms, summarize=summarize)
    else:
        result = scoring.score_wisig(args, fixed, candidate, additional=arms, summarize=summarize,
                                     verify_receiver=True, views=joint.VIEWS[dataset])
    write(args.output, result)


def publish(args):
    from experiments.pamf_lora_main.dura_real_gain_inherited_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage_run import RUNS as caches

    context = read(args.context)
    rt = {key: context[key] for key in swap.RUNTIME_KEYS if key in context}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release/data/target'
    dependencies = [runs / core.RUN, releases / (core.RUN + '-release'), runs / joint.RUN,
                    releases / (joint.RUN + '-release'), runs / REFERENCE, target,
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
    work = sub.add_parser('worker')
    work.add_argument('runtime', type=Path)
    work.add_argument('dataset', choices=swap.DATASETS)
    work.add_argument('gpu', type=int, choices=swap.budget.GPU_PRIORITY)
    upload = sub.add_parser('publish')
    for key in ('repo','output','context','ssh-config'):
        upload.add_argument('--'+key, type=Path, required=True)
    audit = sub.add_parser('score')
    audit.add_argument('--dataset', choices=swap.DATASETS, required=True)
    for key in ('screen','other-screen','short','previous','output','project','dataset-root','control-root','historical-root'):
        audit.add_argument('--'+key, type=Path,
                           required=key in ('screen','other-screen','short','previous','output'))
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args)
    elif args.action == 'score':
        score(args)
    else:
        rt = read(args.runtime)
        if (rt.get('run_id'), rt.get('runner')) != (RUN, MODULE):
            raise ValueError('Wrong locked-prior runtime')
        if args.action == 'dispatch':
            swap.dispatch(rt, args.runtime, verify=frozen, reuse_lora=False)
        else:
            worker(rt, args.dataset, args.gpu)


if __name__ == '__main__':
    main()

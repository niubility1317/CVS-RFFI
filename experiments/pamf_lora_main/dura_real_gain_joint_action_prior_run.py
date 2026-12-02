"""Train the action and prior joint model on the expanded source-U waveforms."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_spectral_likelihood_run as solver
from experiments.pamf_lora_main.dura_real_gain_expanded_source import MULTIPLIER, expanded_pairs
from experiments.pamf_lora_main.dura_real_gain_joint_action_prior import (
    ACTION_LR, IMAGE_EDIT, KERNEL_EDIT, LOG_VARIANCE_EDIT, MAIN_LOG_EDIT, MAIN_PHASE_EDIT,
    PROJECTION_LOSS, VARIANCE_LOSS, JointActionRecovery, practical_probe, prior_parameter_groups,
    training_loss,
)


base, shared, panels = solver.base, solver.shared, solver.panels
RUNS = {'lora': '20261202-phase1-lora-expanded-joint-action-s2026121341-r01',
        'wisig': '20261202-phase1-wisig-expanded-joint-action-s2026121349-r01'}
SEEDS = {'lora': 2026121341, 'wisig': 2026121349}
EPOCHS = {'lora': 2, 'wisig': 6}


def expected(dataset):
    source = solver.expected(dataset)
    return dict(source, method='expanded_source_R07_and_posterior_joint_fit',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset],
                source_U=MULTIPLIER * source['source_U'],
                source_per_session=MULTIPLIER * source['source_per_session'],
                source_U_added=source['source_U'], R02_R07_frozen=False,
                original_R02_R07_weights_frozen=True, R07_action_corrections_trainable=True,
                R02_output_adjustment_trainable=dataset=='wisig',
                source_pair_extension='only_new_physical_U_rows',
                action_lr=ACTION_LR, kernel_perturbation_limit=KERNEL_EDIT,
                main_log_perturbation_limit=MAIN_LOG_EDIT, main_phase_perturbation_limit=MAIN_PHASE_EDIT,
                image_perturbation_limit=IMAGE_EDIT, variance_log_perturbation_limit=LOG_VARIANCE_EDIT,
                projection_loss_weight=PROJECTION_LOSS, variance_loss_weight=VARIANCE_LOSS,
                control='same_weight_original_R02_R07')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    for name in ('screen', 'other-screen', 'output', 'control-root', 'historical-root', 'dataset-root', 'project'):
        truth.add_argument('--' + name, type=Path, required=name in ('screen', 'other-screen', 'output'))
    for action in (publish, truth):
        action.add_argument('--dataset', required=True, choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = shared.source.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(shared.prior.screens.RUNS[dataset],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    if args.action == 'score':
        panels.score(args, comparison='original_R02_R07')
        return
    runtime = read(args.runtime)
    dataset = runtime['dataset']
    if runtime['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected joint action and expanded source run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(JointActionRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=panels.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=JointActionRecovery, contract=expected,
                   objective=training_loss, practical_probe=practical_probe, pair_loader=expanded_pairs,
                   prior_parameter_groups=prior_parameter_groups)


if __name__ == '__main__':
    main()

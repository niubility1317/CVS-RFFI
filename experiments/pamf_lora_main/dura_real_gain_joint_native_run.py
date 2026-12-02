"""Fit and evaluate a new native DURA/real-gain anchor with legal source pairs."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_joint_native import (
    GEOMETRY_WEIGHT, MAX_VARIANCE, MIN_VARIANCE, PAIR_WEIGHT, PHASE_WEIGHT, SPECTRAL_RANGE,
    SPECTRUM_WEIGHT, STAGES, VARIANCE_WEIGHT, WIDTHS, JointNativeRecovery, practical_probe,
    training_loss,
)


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-joint-native-r17-s2026121161-r01',
        'wisig': '20261202-phase1-wisig-joint-native-r17-s2026121169-r01'}
SEEDS = {'lora': 2026121161, 'wisig': 2026121169}
EPOCHS = {'lora': 4, 'wisig': 8}
VIEWS = panels.VIEWS


def expected(dataset):
    return dict(shared.detail.expected(dataset), method='joint_real_gain_coarse_r07_dual_stage',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset],
                initialization='fresh_gain_R02_R07_two_priors_and_clean_detail',
                R02_R07_frozen=False, legacy_components_role='source_severity_and_clean_branch',
                source_observation_storage='host', practical_widths=list(WIDTHS), practical_stages=STAGES,
                cg_per_stage=2, practical_gain_range=SPECTRAL_RANGE, normalized_variance_min=MIN_VARIANCE,
                normalized_variance_max=MAX_VARIANCE, geometry_weight=GEOMETRY_WEIGHT,
                variance_weight=VARIANCE_WEIGHT, phase_weight=PHASE_WEIGHT, spectrum_weight=SPECTRUM_WEIGHT,
                pair_consistency_weight=PAIR_WEIGHT, explicit_center_supervision=True,
                practical_checkpoint_initialization=False, comparative_readout='same_weight_unit_front_gain')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name, required=True, type=Path)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name, type=Path, required=name in ('screen','other-screen','output'))
    for action in (pub,truth):
        action.add_argument('--dataset', required=True, choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = shared.source.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(shared.prior.screens.RUNS[dataset],),
                     additional_sources=(f'{cache}/fit.json',f'{cache}/legal-source-pairs.pt'))
        return
    if args.action == 'score':
        panels.score(args, comparison='gain_disabled')
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected fresh joint native run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapt = partial(JointNativeRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=VIEWS[dataset], adapt=adapt, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(rt, smoke=args.action == 'smoke', architecture=JointNativeRecovery, contract=expected,
                   objective=training_loss, practical_probe=practical_probe)


if __name__ == '__main__':
    main()

"""Fit a paired-source support weight and run the native Practical risk tests."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_source_support import (
    PROPOSAL_WEIGHT, SUPPORT_FLOOR, SUPPORT_WEIGHT, SourceSupportRecovery,
    practical_probe, training_loss,
)


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-r17-source-support-s2026121181-r01',
        'wisig': '20261202-phase1-wisig-r17-source-support-s2026121189-r01'}
SEEDS = {'lora': 2026121181, 'wisig': 2026121189}
VIEWS = panels.VIEWS


def expected(dataset):
    return dict(panels.expected(dataset), method='learned_two_draw_spectral_support',
                seed=SEEDS[dataset], initialization='fresh_window_proposal_support_and_clean_detail',
                support_rule='minimum_of_two_nonnegative_source_edit_doses',
                support_floor=SUPPORT_FLOOR, support_loss_weight=SUPPORT_WEIGHT,
                ungated_proposal_loss_weight=PROPOSAL_WEIGHT,
                control='same_weight_ungated_window_proposal')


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
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    if args.action == 'score':
        panels.score(args, comparison='ungated_proposal')
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected paired-source support run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapt = partial(SourceSupportRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=VIEWS[dataset], adapt=adapt, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(rt, smoke=args.action == 'smoke', architecture=SourceSupportRecovery, contract=expected,
                   objective=training_loss, practical_probe=practical_probe)


if __name__ == '__main__':
    main()

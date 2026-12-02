"""Fit the budget-matched R17 with crossed source receiver sessions."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_run as control
from experiments.pamf_lora_main import dura_real_gain_timing_refinement_run as panels
from experiments.pamf_lora_main.dura_real_gain_source_receiver_crossover import HARDWARE_SEEDS, second_view


base = control.base
RUNS = {'lora': '20261202-phase1-lora-r17-source-rx-crossover-s2026120921-r01',
        'wisig': '20261202-phase1-wisig-r17-source-rx-crossover-s2026120929-r01'}
GPUS = {'lora': 1, 'wisig': 7}
MINIMUM_FREE_MIB = {'lora': 12288, 'wisig': 8192}
POLICY = panels.POLICY
RECEIVERS, COUNTS = POLICY['receivers'], POLICY['counts']
EXTRAS = (('refit_local', 'refit_local_'),)
VIEWS = ('clean', 'practical_low_urban')


def expected(dataset):
    return dict(control.expected(dataset), method='unified_r17_crossed_source_receiver_sessions',
                matched_training_control=control.RUNS[dataset],
                source_hardware_seed=HARDWARE_SEEDS[dataset], retained_first_source_view=True,
                source_randomization='permute_registered_second_view_hardware_within_scene',
                train_batch=control.stage.registered.coverage.BATCH[dataset])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        publish.add_argument('--'+name,type=Path,required=True)
    publish.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        d = args.dataset
        cache = PurePosixPath(control.stage.registered.coverage.RUNS[d])
        base.publish(args.repo,args.output,args.context,args.ssh_config,d,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=(panels.previous.WORST_RUNS[d],),
                     additional_sources=(str(cache/'legal-source-pairs.pt'),str(cache/'fit.json')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected R17 source receiver crossover run')
    anchor = control.stage.registered.projected.ANCHORS[d]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,panels.panel,gpu_index=GPUS[d],minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,views=VIEWS,
                     adapt=partial(control.trust.TrustedStageRecovery,anchor=anchor),routing=control.stage.ROUTING)
    else:
        control.trust.fit(rt,smoke=args.action == 'smoke',anchor=anchor,fit_contract=expected,
                          prior_learning_rate=control.PRIOR_LR,training_endpoints=control.training_endpoints,
                          source_replacement=second_view)


if __name__ == '__main__':
    main()

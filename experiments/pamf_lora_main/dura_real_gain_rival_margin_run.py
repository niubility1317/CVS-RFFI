"""Refit the legal echo-prior recipe with frozen-anchor rival margins."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_echo_identity_run as earlier
from experiments.pamf_lora_main import dura_real_gain_late_shared_prior_run as latest
from experiments.pamf_lora_main import dura_real_gain_rival_margin as objective
from experiments.pamf_lora_main.dura_real_gain_iq_supplement_run import budget_control


DATASET = earlier.DATASET
RUNS = {DATASET: '20261202-phase1-wisig-rival-margin-s2026121499-r01'}
PANEL_COUNT, PANEL_SEED = 800, 2026121499
GPU = 5
EXCLUDED_PANELS = (*latest.EXCLUDED_PANELS, latest.RUNS[DATASET])
POLICY = dict(latest.POLICY, seeds=dict(latest.POLICY['seeds'], wisig=PANEL_SEED),
              counts=dict(latest.POLICY['counts'], wisig=PANEL_COUNT))
ABLATIONS = dict(earlier.ABLATIONS, source_budget='source_budget_')


def expected(dataset):
    return dict(earlier.expected(dataset), method='source_R17_rival_margin_retention',
                rival_anchor='same_legal_R17_source_comparator', rival_anchor_weight=objective.ANCHOR_RIVAL_WEIGHT,
                rival_margin_limit=objective.MAX_MARGIN, rival_margin_teacher_fraction=objective.MIN_MARGIN_FRACTION,
                rival_margin_view_weight=objective.WORST_VIEW_WEIGHT, rival_margin_clean_weight=objective.CLEAN_WEIGHT,
                rival_margin_loss_weight=objective.LOSS_WEIGHT)


def fit(rt, *, smoke):
    source = earlier.source
    earlier.echo.previous.fit(rt, smoke=smoke, anchor=expected(DATASET)['source_anchor'],
                              architecture=earlier.EchoIdentityRecovery, fit_contract=expected,
                              smoke_check=earlier.check_initial, prior_learning_rate=source.base_run.PRIOR_LR,
                              training_endpoints=source.base_run.training_endpoints,
                              training_readout=objective.training_readout,
                              extra_groups=lambda model: ((model.echo_dose, earlier.ECHO_LR),),
                              batch_sizes=None if smoke else source.BATCH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='stage', required=True)
    for stage in ('dispatch', 'fit', 'smoke', 'predict'):
        actions.add_parser(stage).add_argument('runtime', type=Path)
    publish = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = actions.add_parser('score')
    for name in ('screen', 'output', 'project'):
        truth.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.stage == 'score':
        earlier.score(args, policy=POLICY, ablations=ABLATIONS)
        return
    if args.stage == 'publish':
        cache = earlier.echo.stage.registered.coverage.RUNS[DATASET]
        control = earlier.RUNS[DATASET]
        earlier.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                             runs_by_dataset=RUNS, panel_history=EXCLUDED_PANELS,
                             additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt',
                                                 f'{control}/fit.json', f'{control}/model.pt'))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUNS[DATASET]:
        raise ValueError('Unexpected registered rival-margin run')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        select = partial(latest.panel, excluded_panels=EXCLUDED_PANELS, excluded_count=2000,
                         count=PANEL_COUNT, seed=PANEL_SEED)
        run_stages(args.runtime, rt, __spec__.name, select, gpu_index=GPU, minimum_free_mib=8192)
    elif args.stage == 'predict':
        control = partial(budget_control, project=rt['project'])
        earlier.predict(rt, fit_contract=expected, extra_controls=((ABLATIONS['source_budget'], control),))
    else:
        fit(rt, smoke=args.stage == 'smoke')


if __name__ == '__main__':
    main()

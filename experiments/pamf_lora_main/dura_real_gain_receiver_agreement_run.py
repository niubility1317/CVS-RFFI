"""Refit legal WiSig recovery with same-date cross-receiver score agreements."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_echo_identity_run as earlier
from experiments.pamf_lora_main import dura_real_gain_late_shared_prior_run as panels
from experiments.pamf_lora_main import dura_real_gain_phase_map_step_run as latest
from experiments.pamf_lora_main import dura_real_gain_receiver_agreement as objective
from experiments.pamf_lora_main.dura_real_gain_iq_supplement_run import budget_control


DATASET = earlier.DATASET
RUNS = {DATASET: '20261203-phase1-wisig-cross-receiver-score-s2026120349-r02'}
SEED = 2026120349
GPU = (0, 7)
HISTORY = (*latest.WISIG_PANELS, latest.RUNS[DATASET])
POLICY = dict(latest.POLICY, seeds=dict(latest.POLICY['seeds'], wisig=SEED))
ABLATIONS = dict(earlier.ABLATIONS, source_budget='source_budget_')


def expected(dataset):
    return dict(earlier.expected(dataset), method='same_date_cross_receiver_score_error',
                source_receiver_order=list(objective.SOURCE_RECEIVERS), source_day_order=list(objective.SOURCE_DAYS),
                receiver_agreement_weight=objective.LOSS_WEIGHT,
                receiver_agreement_absolute_weight=objective.ABSOLUTE_WEIGHT,
                receiver_agreement_huber_beta=objective.HUBER_BETA,
                receiver_agreement_pairs='same_date_different_receiver_soft_clean_class')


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
                             runs_by_dataset=RUNS, panel_history=HISTORY,
                             additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt',
                                                 f'{control}/fit.json', f'{control}/model.pt'))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUNS[DATASET]:
        raise ValueError('Unexpected registered cross-receiver source run')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        select = partial(panels.panel, excluded_panels=HISTORY, excluded_count=5200,
                         count=POLICY['counts'][DATASET], seed=SEED)
        run_stages(args.runtime, rt, __spec__.name, select, gpu_index=GPU, minimum_free_mib=8192)
    elif args.stage == 'predict':
        control = partial(budget_control, project=rt['project'])
        earlier.predict(rt, fit_contract=expected, extra_controls=((ABLATIONS['source_budget'], control),))
    else:
        fit(rt, smoke=args.stage == 'smoke')


if __name__ == '__main__':
    main()

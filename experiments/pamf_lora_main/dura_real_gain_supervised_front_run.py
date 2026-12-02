"""Refit R02 and R07 under source soft-identity supervision and screen new 14-7 rows."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_echo_identity_run as earlier
from experiments.pamf_lora_main.dura_real_gain_supervised_front import (
    ACTION_LR, COARSE_LR, COARSE_WEIGHT, PROJECTION_WEIGHT, VARIANCE_WEIGHT, SupervisedFrontRecovery,
    fixed_front_control, training_endpoints,
)


DATASET = earlier.DATASET
RUNS = {DATASET: '20261202-phase1-wisig-supervised-front-s2026121449-r01'}
SEED = 2026121449
STEPS = 900
GPU = 7
RECEIVER_INDEX = 2
EXCLUDED_PANEL = earlier.RUNS[DATASET]
POLICY = dict(earlier.panels.POLICY, seeds=dict(earlier.panels.POLICY['seeds'], wisig=SEED))
ABLATIONS = dict(earlier.ABLATIONS, original_frontend='original_front_')


def expected(dataset):
    return dict(earlier.expected(dataset), method='joint_R02_R07_echo_soft_identity', steps=STEPS,
                R07_R02_frozen=False, frozen_guard_R02_R07=True, R02_lr=COARSE_LR, R07_lr=ACTION_LR,
                source_coarse_weight=COARSE_WEIGHT, source_forward_error_weight=PROJECTION_WEIGHT,
                source_variance_weight=VARIANCE_WEIGHT,
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'four_real_echo_attenuations',
                           'R02_coarse', 'R07_action_estimator'])


def panel(rt):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    runs = Path(rt['project']) / 'runs'
    established = read(runs / EXCLUDED_PANEL / 'panel.json')
    original = earlier.panels.panel(rt)
    if established != original:
        raise ValueError('The previous fixed receiver panel differs')
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    previous = np.asarray(original['reference_indices'], dtype=np.int64)
    cohort = receiver_indices(ids, RECEIVER_INDEX)
    if ids[previous].tolist() != original['physical_ids'] or not np.isin(previous, cohort).all():
        raise ValueError('Expected the exact old 14-7 order before selecting distinct rows')
    pool = np.setdiff1d(cohort, previous)
    count = POLICY['counts'][DATASET]
    picked = np.random.default_rng(SEED).choice(pool, count, replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=DATASET, receiver=POLICY['receivers'][DATASET],
                count=count, seed=SEED, historic_exposure=True, excluded_panel=EXCLUDED_PANEL,
                reference_indices=picked.tolist(), physical_ids=ids[picked].tolist())


def front_groups(model):
    physical = model.original.physical
    return ((model.echo_dose, earlier.ECHO_LR), (physical.coarse, COARSE_LR), (physical.estimator, ACTION_LR))


def fit(rt, *, smoke):
    source = earlier.source
    earlier.echo.previous.fit(rt, smoke=smoke, anchor=expected(DATASET)['source_anchor'],
                              architecture=SupervisedFrontRecovery, fit_contract=expected,
                              smoke_check=earlier.check_initial, prior_learning_rate=source.base_run.PRIOR_LR,
                              training_endpoints=training_endpoints, training_readout=source.objective.training_readout,
                              extra_groups=front_groups, batch_sizes=None if smoke else source.BATCH)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='state', required=True)
    for state in ('dispatch', 'smoke', 'fit', 'predict'):
        actions.add_parser(state).add_argument('runtime', type=Path)
    publish = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = actions.add_parser('score')
    for name in ('screen', 'output', 'project'):
        truth.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.state == 'score':
        earlier.score(args, policy=POLICY, ablations=ABLATIONS)
        return
    if args.state == 'publish':
        cache = earlier.echo.stage.registered.coverage.RUNS[DATASET]
        history = (EXCLUDED_PANEL, earlier.panels.shared.prior.screens.RUNS[DATASET])
        earlier.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                             runs_by_dataset=RUNS, panel_history=history,
                             additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUNS[DATASET]:
        raise ValueError('Unexpected registered WiSig supervised front experiment')
    if args.state == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPU, minimum_free_mib=8192)
    elif args.state == 'predict':
        earlier.predict(rt, architecture=SupervisedFrontRecovery, fit_contract=expected,
                        front_control_factory=fixed_front_control)
    else:
        fit(rt, smoke=args.state == 'smoke')


if __name__ == '__main__':
    main()

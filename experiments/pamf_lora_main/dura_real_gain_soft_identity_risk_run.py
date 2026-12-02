"""Refit Practical R17 using soft-identity source risk and score fixed new receiver panels."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coarse_projection_run as budget
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as session
from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk as objective


base_run, base = session.base_run, session.base
RUNS = {'lora': '20261202-phase1-lora-r17-soft-identity-risk-s2026120721-r01',
        'wisig': '20261202-phase1-wisig-r17-soft-identity-risk-s2026120729-r01'}
CONTROL_RUNS = {'lora': '20261202-phase1-lora-r17-session-matched600-s2026120741-r01',
                'wisig': '20261202-phase1-wisig-r17-session-matched600-s2026120749-r01'}
CONTROL_GPUS = {'lora': 1, 'wisig': 0}
PANEL_SEEDS = {'lora': 2026120721, 'wisig': 2026120729}
WISIG_RX_INDEX = 11
RECEIVERS = {'lora': 'rtl_9', 'wisig': f'index-{WISIG_RX_INDEX}'}
COUNTS = {'lora': 800, 'wisig': 1200}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)
BATCH, GPUS, MINIMUM_FREE_MIB = budget.BATCH, budget.GPUS, budget.MINIMUM_FREE_MIB


def panel(rt):
    dataset = rt['dataset']
    seed, count = PANEL_SEEDS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    if dataset == 'lora':
        rows = dict(blind_order_indices=rng.choice(2000, count, replace=False).tolist())
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        ids = np.load(Path(rt['project']) / 'runs' / REFERENCE / 'physical_ids.npy', allow_pickle=False)
        selected = rng.choice(receiver_indices(ids, WISIG_RX_INDEX), count, replace=False)
        rows = dict(physical_ids=ids[selected].tolist(), reference_indices=selected.tolist())
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RECEIVERS[dataset], seed=seed,
                count=count, historic_exposure=True, **rows)


def expected(dataset):
    return dict(session.expected(dataset), method='unified_r17_session_soft_identity_excess',
                steps=600, train_batch=BATCH[dataset], grouping='acquisition_session_times_soft_clean_teacher',
                soft_identity_max_unnormalized_multiplier=objective.MAX_IDENTITY_MULTIPLIER,
                soft_identity_support_shrinkage=objective.MASS_SHRINKAGE,
                identity_weight_applies_to='paired_practical_excess_only', hard_pseudolabels=0)


def control_expected(dataset):
    return dict(session.expected(dataset), method='unified_r17_session_risk_matched600',
                steps=600, train_batch=BATCH[dataset], matched_soft_identity_run=RUNS[dataset])


def control_panel(rt):
    dataset = rt['dataset']
    value = read(Path(rt['project']) / 'runs' / RUNS[dataset] / 'panel.json')
    expected_fields = dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset,
                           receiver=RECEIVERS[dataset], count=COUNTS[dataset],
                           seed=PANEL_SEEDS[dataset], historic_exposure=True)
    if any(value.get(key) != expected for key, expected in expected_fields.items()):
        raise ValueError('Expected the unchanged soft-identity peer panel')
    return value


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for stage in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(stage).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    publish.add_argument('--arm', choices=('soft_identity', 'session_control'), default='soft_identity')
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        control = args.arm == 'session_control'
        cache = PurePosixPath(base_run.stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=CONTROL_RUNS if control else RUNS,
                     panel_history=(RUNS[dataset],) if control else (),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    control = rt['run_id'] == CONTROL_RUNS[dataset]
    if not control and rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected source soft-identity R17 run')
    fit_contract = control_expected if control else expected
    anchor = base_run.stage.registered.projected.ANCHORS[dataset]
    model = base_run.trust.TrustedStageRecovery
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, control_panel if control else panel,
                   gpu_index=(CONTROL_GPUS if control else GPUS)[dataset], minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=fit_contract, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(model, anchor=anchor), routing=base_run.stage.ROUTING)
    else:
        smoke = args.action == 'smoke'
        training_readout = session.objective.training_readout if control else objective.training_readout
        base_run.trust.fit(rt, smoke=smoke, anchor=anchor, fit_contract=fit_contract,
                           prior_learning_rate=base_run.PRIOR_LR, training_endpoints=base_run.training_endpoints,
                           batch_sizes=None if smoke else BATCH, training_readout=training_readout)


if __name__ == '__main__':
    main()

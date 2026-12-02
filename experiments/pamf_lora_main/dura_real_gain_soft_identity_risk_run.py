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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for stage in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(stage).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = PurePosixPath(base_run.stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected source soft-identity R17 run')
    anchor = base_run.stage.registered.projected.ANCHORS[dataset]
    model = base_run.trust.TrustedStageRecovery
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(model, anchor=anchor), routing=base_run.stage.ROUTING)
    else:
        smoke = args.action == 'smoke'
        base_run.trust.fit(rt, smoke=smoke, anchor=anchor, fit_contract=expected,
                           prior_learning_rate=base_run.PRIOR_LR, training_endpoints=base_run.training_endpoints,
                           batch_sizes=None if smoke else BATCH, training_readout=objective.training_readout)


if __name__ == '__main__':
    main()

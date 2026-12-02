"""Train an R17 fusion with receiver-session risk correction on source only."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_source_session_risk as objective
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_run as base_run


base = base_run.base
RUNS = {'lora': '20261202-phase1-lora-r17-session-risk-s2026120611-r01',
        'wisig': '20261202-phase1-wisig-r17-session-risk-s2026120619-r01'}
SEEDS = {'lora': 2026120611, 'wisig': 2026120619}
GPUS = {'lora': 3, 'wisig': 7}
COUNTS = {'lora': 800, 'wisig': 1200}
WISIG_RX_INDEX = 9
RECEIVERS = {'lora': 'b200_mini_2', 'wisig': f'index-{WISIG_RX_INDEX}'}
LORA_PREVIOUS = '20261130-phase1-lora-r07-evidence-gain-s2026115641-r01'
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)


def select_panel(rt):
    dataset = rt['dataset']
    top = Path(rt['project']) / 'runs'
    seed, receiver, count = SEEDS[dataset], RECEIVERS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    if dataset == 'lora':
        previous = read(top / LORA_PREVIOUS / 'panel.json')
        used = np.asarray(previous['blind_order_indices'])
        if (previous['receiver'] != receiver or previous['status'] != 'FIXED_BEFORE_PREDICTION'
                or used.shape != (800,) or len(np.unique(used)) != 800 or ((used < 0) | (used >= 2000)).any()):
            raise ValueError('The single registered B200 mini panel must be excluded')
        eligible = np.setdiff1d(np.arange(2000), used)
        rows = dict(blind_order_indices=rng.choice(eligible, count, replace=False).tolist(),
                    excluded_panels=[LORA_PREVIOUS])
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        ids = np.load(top / REFERENCE / 'physical_ids.npy', allow_pickle=False)
        eligible = receiver_indices(ids, WISIG_RX_INDEX)
        chosen = rng.choice(eligible, count, replace=False)
        rows = dict(physical_ids=ids[chosen].tolist(), reference_indices=chosen.tolist())
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=receiver,
                seed=seed, count=count, historic_exposure=True, **rows)


def expected(dataset):
    return dict(base_run.expected(dataset), method='unified_r17_source_acquisition_session_regret',
                seed=SEEDS[dataset], session_ema=objective.EMA_RATE, session_temperature=objective.TEMPERATURE,
                session_robust_fraction=objective.ROBUST_FRACTION, session_loss_weight=objective.LOSS_WEIGHT,
                session_clean_weight=objective.CLEAN_WEIGHT, grouping='source_receiver_acquisition_session')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish = sub.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, type=Path, required=True)
    publish.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = PurePosixPath(base_run.stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(LORA_PREVIOUS,) if dataset == 'lora' else (),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected source-session R17 run')
    anchor = base_run.stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, select_panel, gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(base_run.trust.TrustedStageRecovery, anchor=anchor), routing=base_run.stage.ROUTING)
    else:
        base_run.trust.fit(rt, smoke=args.action == 'smoke', anchor=anchor, fit_contract=expected,
                           prior_learning_rate=base_run.PRIOR_LR, training_endpoints=base_run.training_endpoints,
                           training_readout=objective.training_readout)


if __name__ == '__main__':
    main()

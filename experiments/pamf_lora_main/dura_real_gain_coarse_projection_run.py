"""Refit the Practical R02 real-gain coarse proposal and run paired blind screens."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as prior_run
from experiments.pamf_lora_main.dura_real_gain_coarse_projection import (
    CLEAN_PROJECTION_WEIGHT,
    GAIN_LIMIT,
    PROJECTION_LOSS_WEIGHT,
    ProjectedCoarseRecovery,
    training_endpoints,
)


base_run = prior_run.base_run
base = prior_run.base
RUNS = {'lora': '20261202-phase1-lora-r02-projection-s2026120661-r01',
        'wisig': '20261202-phase1-wisig-r02-projection-s2026120669-r01'}
PANEL_SEEDS = {'lora': 2026120661, 'wisig': 2026120669}
GPUS = {'lora': 1, 'wisig': 5}
MINIMUM_FREE_MIB = {'lora': 12288, 'wisig': 8192}
BATCH = {'lora': 8, 'wisig': 30}
WISIG_RX_INDEX = 10
RECEIVERS = {'lora': 'rtl_8', 'wisig': f'index-{WISIG_RX_INDEX}'}
COUNTS = {'lora': 800, 'wisig': 1200}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)
COARSE_LR = 8e-4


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
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RECEIVERS[dataset],
                seed=seed, count=count, historic_exposure=True, **rows)


def expected(dataset):
    return dict(prior_run.expected(dataset), method='unified_source_projected_r02_gain',
                steps=600, train_batch=BATCH[dataset],
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'R02_real_gain'],
                coarse_gain_bound=GAIN_LIMIT, coarse_projection_loss=PROJECTION_LOSS_WEIGHT,
                coarse_clean_weight=CLEAN_PROJECTION_WEIGHT, coarse_learning_rate=COARSE_LR,
                coarse_target='source_paired_real_spectral_projection', fit_uses_per_packet_r07_adjoint=True)


def coarse_group(model):
    return ((model.coarse_gain, COARSE_LR),)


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
                     runs_by_dataset=RUNS, panel_history=(),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected Practical R02 projection run')
    anchor = base_run.stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(ProjectedCoarseRecovery, anchor=anchor), routing=base_run.stage.ROUTING)
    else:
        smoke = args.action == 'smoke'
        base_run.trust.fit(rt, smoke=smoke, anchor=anchor, architecture=ProjectedCoarseRecovery,
                           fit_contract=expected, prior_learning_rate=base_run.PRIOR_LR,
                           training_endpoints=training_endpoints, extra_groups=coarse_group,
                           batch_sizes=None if smoke else BATCH, training_readout=prior_run.objective.training_readout)


if __name__ == '__main__':
    main()

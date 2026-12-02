"""Refit and blind-test a per-sample R17 observation likelihood on Practical."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_soft_identity_risk_run as previous
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as session
from experiments.pamf_lora_main.dura_real_gain_robust_likelihood import (
    MIN_PRECISION_SCALE,
    POWER_SMOOTHING,
    RobustLikelihoodRecovery,
    training_endpoints,
    without_robust_likelihood,
)


base_run, base = session.base_run, session.base
RUNS = {'lora': '20261202-phase1-lora-r17-robust-likelihood-s2026120761-r01',
        'wisig': '20261202-phase1-wisig-r17-robust-likelihood-s2026120769-r01'}
PANEL_SEEDS = {'lora': 2026120761, 'wisig': 2026120769}
RECEIVERS, COUNTS = previous.RECEIVERS, previous.COUNTS
BATCH, MINIMUM_FREE_MIB = previous.BATCH, previous.MINIMUM_FREE_MIB
GPUS = {'lora': 1, 'wisig': 7}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)
EXTRAS = (('refit_local', 'refit_local_'), ('likelihood_disabled', 'likelihood_disabled_'))


def panel(rt):
    dataset = rt['dataset']
    used = previous.control_panel(rt)
    seed, count = PANEL_SEEDS[dataset], COUNTS[dataset]
    rng = np.random.default_rng(seed)
    if dataset == 'lora':
        eligible = np.arange(2000)
        prior_rows = np.asarray(used['blind_order_indices'])
        columns = dict(blind_order_indices=rng.choice(np.setdiff1d(eligible, prior_rows), count, replace=False).tolist())
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        ids = np.load(Path(rt['project']) / 'runs' / REFERENCE / 'physical_ids.npy', allow_pickle=False)
        eligible = receiver_indices(ids, previous.WISIG_RX_INDEX)
        prior_rows = np.asarray(used['reference_indices'])
        if ids[prior_rows].tolist() != used['physical_ids']:
            raise ValueError('The previous screen must follow the registered WiSig order')
        rows = rng.choice(np.setdiff1d(eligible, prior_rows), count, replace=False)
        columns = dict(physical_ids=ids[rows].tolist(), reference_indices=rows.tolist())
    if (prior_rows.shape != (count,) or len(np.unique(prior_rows)) != count
            or not np.isin(prior_rows, eligible).all()):
        raise ValueError('Expected a valid prior panel on the same receiver')
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RECEIVERS[dataset],
                seed=seed, count=count, historic_exposure=True, excludes=previous.RUNS[dataset], **columns)


def expected(dataset):
    return dict(session.expected(dataset), method='unified_r17_two_reference_robust_likelihood',
                steps=600, train_batch=BATCH[dataset], likelihood_reference='native_real_gain_and_current_r17',
                smoothing_samples=POWER_SMOOTHING, minimum_raw_precision_scale=MIN_PRECISION_SCALE,
                packet_mean_precision_preserved=True, source_target_uses_weighted_adjoint=True,
                same_checkpoint_likelihood_ablation=True)


def smoke_check(model, received, *, dataset):
    _, local, posterior, _ = base.native_parts(model.original, received, dataset)
    reference = local if model.anchor == 'real_gain' else posterior
    torch.testing.assert_close(without_robust_likelihood(model, received), reference, atol=0, rtol=0)
    output, _, _, _ = base.native_parts(model, received, dataset, routing=base_run.stage.ROUTING)
    if not output.isfinite().all():
        raise FloatingPointError('Expected finite per-sample MAP output in the actual source contract')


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
        d = args.dataset
        cache = PurePosixPath(base_run.stage.registered.coverage.RUNS[d])
        base.publish(args.repo, args.output, args.context, args.ssh_config, d, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(previous.RUNS[d],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    d = rt['dataset']
    if rt['run_id'] != RUNS[d]:
        raise ValueError('Unexpected R17 robust likelihood run')
    anchor = base_run.stage.registered.projected.ANCHORS[d]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[d], minimum_free_mib=MINIMUM_FREE_MIB[d])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(RobustLikelihoodRecovery, anchor=anchor), routing=base_run.stage.ROUTING,
                     diagnostic=(EXTRAS[1][1], without_robust_likelihood))
    else:
        smoke = args.action == 'smoke'
        base_run.trust.fit(rt, smoke=smoke, anchor=anchor, architecture=RobustLikelihoodRecovery,
                           fit_contract=expected, smoke_check=smoke_check, prior_learning_rate=base_run.PRIOR_LR,
                           training_endpoints=training_endpoints, batch_sizes=None if smoke else BATCH,
                           training_readout=session.objective.training_readout)


if __name__ == '__main__':
    main()

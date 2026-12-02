"""Jointly fit R07 and the R17 priors with a learned correlated likelihood on source pairs."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as session
from experiments.pamf_lora_main import dura_real_gain_timing_refinement_run as previous
from experiments.pamf_lora_main.dura_real_gain_colored_innovation import (
    ACTION_WEIGHT,
    LAG_WEIGHT,
    MAX_LAG,
    VARIANCE_WEIGHT,
    ColoredInnovationRecovery,
    training_endpoints,
    without_colored_innovation,
)


stationary, base = session.base_run, session.base
RUNS = {'lora': '20261202-phase1-lora-r17-colored-innovation-s2026120861-r01',
        'wisig': '20261202-phase1-wisig-r17-colored-innovation-s2026120869-r01'}
SEEDS = {'lora': 2026120861, 'wisig': 2026120869}
GPUS, MINIMUM_FREE_MIB = previous.GPUS, previous.MINIMUM_FREE_MIB
POLICY = previous.POLICY
RECEIVERS, COUNTS = POLICY['receivers'], POLICY['counts']
BATCH = {'lora': 8, 'wisig': 30}
STEPS = 900
EXTRAS = (('refit_local', 'refit_local_'), ('unweighted', 'unweighted_'))


def expected(dataset):
    return dict(session.expected(dataset), method='unified_r17_colored_source_likelihood',
                seed=SEEDS[dataset], steps=STEPS, train_batch=BATCH[dataset], R02_R07_frozen=False,
                R02_frozen=True, R07_backbone_frozen=True, warm_map='r65_scalar_residual_reuse',
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'R07_action_variance_heads',
                           'first_order_innovation_precision'], lag_limit=MAX_LAG, lag_weight=LAG_WEIGHT,
                source_action_weight=ACTION_WEIGHT, source_variance_weight=VARIANCE_WEIGHT,
                same_checkpoint_unweighted_ablation=True)


def extra_groups(model):
    estimator = model.original.physical.estimator
    return ((estimator.core.out, 2e-5), (estimator.global_head, 2e-5), (model.lag_head, 5e-4))


@torch.no_grad()
def check_initial(model, received, *, dataset):
    _, local, posterior, _ = base.native_parts(model.original, received, dataset)
    reference = local if model.anchor == 'real_gain' else posterior
    unweighted = without_colored_innovation(model, received)
    weighted = model.recover(received)[0]
    torch.testing.assert_close(unweighted, reference, rtol=3e-4, atol=1e-5)
    torch.testing.assert_close(weighted, unweighted, rtol=1e-6, atol=1e-6)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(action).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for arg in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + arg, type=Path, required=True)
    pub.add_argument('--dataset', choices=tuple(RUNS), required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = PurePosixPath(stationary.stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(previous.previous.WORST_RUNS[dataset],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected colored-innovation R17 run')
    anchor = stationary.stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, previous.panel, gpu_index=GPUS[dataset],
                   minimum_free_mib=MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(ColoredInnovationRecovery, anchor=anchor), routing=stationary.stage.ROUTING,
                     diagnostic=(EXTRAS[1][1], without_colored_innovation))
    else:
        smoke = args.action == 'smoke'
        stationary.trust.fit(rt, smoke=smoke, anchor=anchor, architecture=ColoredInnovationRecovery,
                             fit_contract=expected, smoke_check=check_initial,
                             prior_learning_rate=stationary.PRIOR_LR, training_endpoints=training_endpoints,
                             training_readout=session.objective.training_readout, extra_groups=extra_groups,
                             batch_sizes=None if smoke else BATCH)


if __name__ == '__main__':
    main()

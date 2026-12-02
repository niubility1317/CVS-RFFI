"""Train all R17 priors with the source MAP stationary equation, then screen Practical."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_stage_echo_run as previous
from experiments.pamf_lora_main import dura_real_gain_stage_trust_run as trust
from experiments.pamf_lora_main.dura_real_gain_stationary_prior import (
    CLEAN_PRIOR_WEIGHT,
    PRIOR_LOSS_WEIGHT,
    SOURCE_COMPENSATION_LIMIT,
    STAGE_WEIGHTS,
    training_endpoints,
)


stage = trust.stage
RUNS = {'lora': '20261202-phase1-lora-r17-prior-target-s2026120581-r01',
        'wisig': '20261202-phase1-wisig-r17-prior-target-s2026120589-r01'}
SEEDS = {'lora': 2026120581, 'wisig': 2026120589}
GPUS = {'lora': 5, 'wisig': 7}
STEPS = 1200
PRIOR_LR = 3e-5
COUNTS, RECEIVERS, base = stage.COUNTS, stage.RECEIVERS, stage.base
PANEL_SEEDS = dict(stage.PANEL_SEEDS, wisig=SEEDS['wisig'])
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)


def history(dataset):
    runs = (previous.RUNS[dataset],)
    return runs if dataset == 'lora' else (*previous.history(dataset), *runs)


def expected(dataset):
    return dict(trust.expected(dataset), method='unified_r17_source_stationary_proposals',
                seed=SEEDS[dataset], steps=STEPS,
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors'], R17_priors_frozen=False,
                priors_lr=PRIOR_LR, prior_target_loss=PRIOR_LOSS_WEIGHT, clean_prior_target_loss=CLEAN_PRIOR_WEIGHT,
                prior_stage_weights=list(STAGE_WEIGHTS), prior_target_relative_limit=SOURCE_COMPENSATION_LIMIT)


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
        cache = PurePosixPath(stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=history(dataset),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected source-supervised Practical prior run')
    anchor = stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        panel = partial(stage.panel, seeds=PANEL_SEEDS, panels=history, wisig_prior_count=6200)
        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(trust.TrustedStageRecovery, anchor=anchor), routing=stage.ROUTING)
    else:
        trust.fit(rt, smoke=args.action == 'smoke', anchor=anchor, fit_contract=expected,
                  prior_learning_rate=PRIOR_LR, training_endpoints=training_endpoints)


if __name__ == '__main__':
    main()

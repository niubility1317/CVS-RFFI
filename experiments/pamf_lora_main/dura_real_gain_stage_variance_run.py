"""Screen source-calibrated R07 variance in each R17 solve, with matched seeds."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_source_session_risk_run as matched
from experiments.pamf_lora_main.dura_real_gain_stage_variance import (
    CLEAN_LOSS_WEIGHT,
    VARIANCE_FACTOR,
    VARIANCE_LOSS_WEIGHT,
    CalibratedStageRecovery,
    training_endpoints,
)


base = matched.base
RUNS = {'lora': '20261202-phase1-lora-r17-stage-variance-s2026120631-r01',
        'wisig': '20261202-phase1-wisig-r17-stage-variance-s2026120639-r01'}
GPUS = {'lora': 3, 'wisig': 7}
POLICY, COUNTS, RECEIVERS = matched.POLICY, matched.COUNTS, matched.RECEIVERS
CALIBRATION_LR = 8e-4


def panel(rt):
    dataset = rt['dataset']
    previous = Path(rt['project']) / 'runs' / matched.RUNS[dataset]
    value = read(previous / 'panel.json')
    if (value['status'], value['dataset'], value['receiver'], value['count'], value['seed']) != (
            'FIXED_BEFORE_PREDICTION', dataset, RECEIVERS[dataset], COUNTS[dataset], matched.SEEDS[dataset]):
        raise ValueError('Expected the fixed matched exposure panel')
    return value


def expected(dataset):
    return dict(matched.expected(dataset), method='unified_r17_stage_variance_calibration',
                trainable=['shared_stage_real_gain_conditioner', 'R17_all_priors', 'stage_noise_calibration'],
                solver_variance_factor=VARIANCE_FACTOR, solver_variance_loss=VARIANCE_LOSS_WEIGHT,
                clean_variance_loss=CLEAN_LOSS_WEIGHT, variance_lr=CALIBRATION_LR,
                prior_targets_match_effective_variance=True, matched_seed_arm=matched.RUNS[dataset])


def calibration_group(model):
    return ((model.noise_calibration, CALIBRATION_LR),)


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
        cache = PurePosixPath(matched.base_run.stage.registered.coverage.RUNS[dataset])
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(matched.RUNS[dataset],),
                     additional_sources=(str(cache / 'legal-source-pairs.pt'), str(cache / 'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected Practical stage variance run')
    anchor = matched.base_run.stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(CalibratedStageRecovery, anchor=anchor), routing=matched.base_run.stage.ROUTING)
    else:
        matched.base_run.trust.fit(rt, smoke=args.action == 'smoke', anchor=anchor,
                                   architecture=CalibratedStageRecovery, fit_contract=expected,
                                   prior_learning_rate=matched.base_run.PRIOR_LR,
                                   training_endpoints=training_endpoints, extra_groups=calibration_group,
                                   training_readout=matched.objective.training_readout)


if __name__ == '__main__':
    main()

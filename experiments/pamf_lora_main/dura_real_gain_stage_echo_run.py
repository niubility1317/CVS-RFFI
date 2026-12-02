"""Run a Practical screen with a source-calibrated two-sided R07 correction."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_stage_trust_run as previous
from experiments.pamf_lora_main.dura_real_gain_stage_echo import ECHO_LIMIT, LAGS, EchoRecalibratedRecovery


stage = previous.stage
RUNS = {'lora': '20261202-phase1-lora-r07-echo-stage-s2026120541-r01',
        'wisig': '20261202-phase1-wisig-r07-echo-stage-s2026120549-r01'}
SEEDS = {'lora': 2026120541, 'wisig': 2026120549}
GPUS = {'lora': 1, 'wisig': 7}
COUNTS, RECEIVERS, base = stage.COUNTS, stage.RECEIVERS, stage.base
PANEL_SEEDS = dict(stage.PANEL_SEEDS, wisig=SEEDS['wisig'])
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=PANEL_SEEDS)


def history(dataset):
    runs = (previous.RUNS[dataset],)
    return runs if dataset == 'lora' else (*previous.history(dataset), *runs)


def expected(dataset):
    return dict(previous.expected(dataset), method='unified_r07_two_sided_echo_stage_real_gain',
                seed=SEEDS[dataset], echo_lags=list(LAGS), echo_l1_limit=ECHO_LIMIT,
                echo_calibration='legal_source_paired_observation', r07_action_changed=True)


@torch.no_grad()
def check_initial(model, received, *, dataset):
    fitted = model.echo_transfer.clone()
    model.echo_transfer.zero_()
    try:
        stage.check_initial(model, received, dataset=dataset)
    finally:
        model.echo_transfer.copy_(fitted)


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
        raise ValueError('Unexpected Practical R07 echo run')
    anchor = stage.registered.projected.ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        select = partial(stage.panel, seeds=PANEL_SEEDS, panels=history, wisig_prior_count=5000)
        run_stages(args.runtime, rt, __spec__.name, select, gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt, fit_contract=expected, receivers=RECEIVERS, counts=COUNTS,
                     adapt=partial(EchoRecalibratedRecovery, anchor=anchor), routing=stage.ROUTING)
    else:
        previous.fit(rt, smoke=args.action == 'smoke', anchor=anchor, architecture=EchoRecalibratedRecovery,
                     fit_contract=expected, smoke_check=check_initial)


if __name__ == '__main__':
    main()

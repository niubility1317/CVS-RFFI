"""Check the frozen coordinate prior on the previously fixed RTL-4 Clean panel."""

import argparse
from functools import partial
import os
from pathlib import Path

from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_component_replay as panel_spec
from experiments.pamf_lora_main import dura_real_gain_coordinate_prior_run as candidate


DATASET = 'lora'
RUN = '20261202-diagnostic-lora-rtl4-coordinate-clean-s2026121271-r01'
VIEWS = ('clean',)


def select_panel(runtime):
    old = Path(runtime['project']) / 'runs' / panel_spec.RUNS[DATASET]
    archived = read(old / 'panel.json')
    if (archived != panel_spec.select_panel(runtime)
            or read(old / 'state.json')['status'] != 'PREDICTIONS_FROZEN'):
        raise ValueError('Expected the previous frozen RTL-4 panel without resampling')
    return archived


def predict(runtime):
    root = Path(runtime['run_root'])
    parent = Path(runtime['project']) / 'runs' / candidate.RUNS[DATASET]
    if read(parent / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('Expected the exact frozen coordinate-prior checkpoint')
    for name in ('fit.json', 'model.pt'):
        (root / name).symlink_to((parent / name).resolve(strict=True))
    adapter = partial(candidate.CoordinateRecovery, anchor=candidate.expected(DATASET)['source_anchor'])
    candidate.base.predict(runtime, fit_contract=candidate.expected, receivers=panel_spec.RX,
                           counts=panel_spec.COUNTS, views=VIEWS, adapt=adapter,
                           routing=candidate.shared.ROUTING, screen_anchor='posterior')


def score(args):
    from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
    from experiments.pamf_lora_main.dura_real_gain_inherited_score import score_lora
    from experiments.pamf_lora_main.dura_real_gain_lifted_clean_replica import summarize

    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or args.output.exists():
        raise ValueError('Independent CPU scoring requires a new output')
    if read(args.screen / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('The complete RTL-4 prediction must freeze before truth')
    panel, values = screen.frozen(args.screen, DATASET, **panel_spec.POLICY, views=VIEWS)
    result = score_lora(args, panel, {'clean': values['clean']}, views=VIEWS, summarize=summarize,
                        additional={'same_forward_anchor': {'clean': values['anchor_clean']}})
    result.update(truth_last=True, parent_run=candidate.RUNS[DATASET], diagnostic_only=True)
    write(args.output, result)
    print('COORDINATE_RTL4_CLEAN_SCORED', args.output, flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'predict'):
        sub.add_parser(action).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + name, required=True, type=Path)
    for name in ('screen', 'output', 'control-root', 'historical-root', 'dataset-root'):
        truth.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'publish':
        parent = candidate.RUNS[DATASET]
        original = panel_spec.RUNS[DATASET]
        files = tuple(f'{parent}/{name}' for name in ('fit.json', 'model.pt', 'state.json'))
        files += tuple(f'{original}/{name}' for name in ('panel.json', 'state.json'))
        candidate.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET,
                               runner=__spec__.name, runs_by_dataset={DATASET: RUN}, panel_history=(),
                               additional_sources=files)
        return
    if args.action == 'score':
        score(args)
        return
    runtime = read(args.runtime)
    if (runtime['dataset'], runtime['run_id']) != (DATASET, RUN):
        raise ValueError('Unexpected coordinate Clean diagnostic run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, select_panel, gpu_index=panel_spec.GPUS[DATASET],
                   minimum_free_mib=panel_spec.MINIMUM_FREE[DATASET], stages=('predict',))
    else:
        predict(runtime)


if __name__ == '__main__':
    main()

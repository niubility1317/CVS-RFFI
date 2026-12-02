"""Train and score the coordinate-aware two-stage Practical recovery."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import (
    CG_STEPS, CONSISTENCY_WEIGHT, COVERAGE_FLOOR, EDIT_LIMIT, GAIN_LIMIT, LIKE_LIMIT,
    SHAPE_WEIGHT, STAGES, WIDTHS, CoordinateRecovery, practical_probe, training_loss,
)


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-coordinate-prior-s2026121261-r01',
        'wisig': '20261202-phase1-wisig-coordinate-prior-s2026121269-r01'}
SEEDS = {'lora': 2026121261, 'wisig': 2026121269}
BATCHES = {'lora': 16, 'wisig': 96}
EPOCHS = {'lora': 4, 'wisig': 10}


def expected(dataset):
    return dict(shared.detail.expected(dataset), method='phase_complement_delay_coordinate_prior',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset], fit_batch=BATCHES[dataset],
                initialization='fresh_multiscale_coordinate_prior_real_gain_and_clean_detail',
                source_observation_storage='host', levels=0, phase_closure_weight=SHAPE_WEIGHT,
                practical_phase_tiles=8 if dataset == 'lora' else 1,
                low_severity_readout='learned_detail_around_real_gain' if dataset == 'lora'
                else 'learned_detail_around_direct',
                prior_widths=list(WIDTHS), practical_stages=STAGES, cg_steps_per_stage=CG_STEPS,
                practical_gain_limit=GAIN_LIMIT, practical_edit_limit=EDIT_LIMIT,
                likelihood_ratio_cap=LIKE_LIMIT, adjoint_support_floor=COVERAGE_FLOOR,
                paired_consistency_weight=CONSISTENCY_WEIGHT, control='same_weight_without_real_gain')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'smoke', 'fit', 'predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    publish, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    for name in ('screen', 'other-screen', 'output', 'control-root', 'historical-root', 'dataset-root', 'project'):
        truth.add_argument('--' + name, type=Path, required=name in ('screen', 'other-screen', 'output'))
    for action in (publish, truth):
        action.add_argument('--dataset', required=True, choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = shared.source.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(shared.prior.screens.RUNS[dataset],),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt'))
        return
    if args.action == 'score':
        panels.score(args, comparison='without_real_gain')
        return
    runtime = read(args.runtime)
    dataset = runtime['dataset']
    if runtime['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected coordinate prior run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(CoordinateRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=panels.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=CoordinateRecovery,
                   contract=expected, objective=training_loss, practical_probe=practical_probe)


if __name__ == '__main__':
    main()

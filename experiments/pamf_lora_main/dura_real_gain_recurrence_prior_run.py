"""Fit repeated-symbol evidence and new priors on source Practical packets."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import SHAPE_WEIGHT
from experiments.pamf_lora_main.dura_real_gain_recurrence_prior import (
    EVIDENCE_LIMIT, GAIN_RANGE, LIKELIHOOD_CAP, LORA_EDIT_LIMIT, LO_REPEAT, PAIR_WEIGHT,
    RECURRENCE_PRECISION, REPEAT_WEIGHT, STAGES, WIDTHS, WI_REPEAT, RecurrenceRecovery,
    practical_probe, training_loss,
)


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-recurrence-prior-s2026121321-r01',
        'wisig': '20261202-phase1-wisig-recurrence-prior-s2026121329-r01'}
SEEDS = {'lora': 2026121321, 'wisig': 2026121329}
BATCHES = {'lora': 16, 'wisig': 96}
EPOCHS = {'lora': 3, 'wisig': 14}


def expected(dataset):
    lora = dataset == 'lora'
    return dict(shared.detail.expected(dataset), method='native_repeated_evidence_dura_real_gain',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset], fit_batch=BATCHES[dataset],
                initialization='fresh_two_stage_prior_gain_and_clean_detail', levels=0,
                phase_closure_weight=SHAPE_WEIGHT, source_observation_storage='host',
                practical_initial_state='native_real_gain' if lora else 'original_R02_coarse',
                practical_stages=STAGES, cg_steps_per_stage=2, prior_widths=list(WIDTHS),
                recurrence_layout=list(LO_REPEAT if lora else WI_REPEAT),
                clean_phase_groups=8 if lora else 1, recurrence_precision=RECURRENCE_PRECISION,
                recurrence_gain_range=GAIN_RANGE, recurrence_source_loss_weight=REPEAT_WEIGHT,
                evidence_norm_cap=EVIDENCE_LIMIT, practical_edit_cap=LORA_EDIT_LIMIT if lora else None,
                likelihood_ratio_cap=LIKELIHOOD_CAP[0 if lora else 1],
                paired_source_consistency_weight=PAIR_WEIGHT,
                control='same_weight_without_repeated_evidence_gain')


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
        panels.score(args, comparison='without_repeated_evidence_gain')
        return
    runtime = read(args.runtime)
    dataset = runtime['dataset']
    if runtime['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected recurrence prior run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(RecurrenceRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=panels.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=RecurrenceRecovery, contract=expected,
                   objective=training_loss, practical_probe=practical_probe)


if __name__ == '__main__':
    main()

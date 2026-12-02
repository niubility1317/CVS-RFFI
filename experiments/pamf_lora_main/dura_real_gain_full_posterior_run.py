"""Fit the two-stage multiscale prior and evaluate the fixed Practical panels."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_full_posterior import (
    DETAIL_WEIGHT, FIRST_STAGE_WEIGHT, GAIN_RANGE, LIKELIHOOD_BIAS, PAIR_WEIGHT, RATIO_CAP,
    SPECTRUM_WEIGHT, STAGES, WIDTHS, FullPosteriorRecovery, practical_probe, training_loss,
)
from experiments.pamf_lora_main.dura_real_gain_inverse_prior import CG_STEPS


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-full-posterior-s2026121241-r01',
        'wisig': '20261202-phase1-wisig-full-posterior-s2026121249-r01'}
SEEDS = {'lora': 2026121241, 'wisig': 2026121249}
BATCHES = {'lora': 16, 'wisig': 96}
EPOCHS = {'lora': 6, 'wisig': 16}


def expected(dataset):
    return dict(shared.detail.expected(dataset), method='multiscale_full_iq_posterior_real_gain',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset], fit_batch=BATCHES[dataset],
                initialization='new_two_multiscale_core_prior_and_shared_positive_real_gain',
                source_observation_storage='host', levels=0, phase_closure_weight=DETAIL_WEIGHT,
                clean_edit_fraction=0., edit_limit=None, scoped_clean_unchanged=True,
                low_severity_readout='real_gain' if dataset == 'lora' else 'direct',
                prior_widths=list(WIDTHS), practical_stages=STAGES, cg_steps_per_stage=CG_STEPS,
                prior_gain_range=GAIN_RANGE, likelihood_ratio_cap=RATIO_CAP,
                initial_likelihood_logit=LIKELIHOOD_BIAS, prior_pair_weight=PAIR_WEIGHT,
                prior_spectrum_weight=SPECTRUM_WEIGHT, first_stage_iq_weight=FIRST_STAGE_WEIGHT,
                control='same_weight_without_real_gain')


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
        raise ValueError('Unexpected full posterior run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(FullPosteriorRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=panels.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=FullPosteriorRecovery,
                   contract=expected, objective=training_loss, practical_probe=practical_probe, train_detail=False)


if __name__ == '__main__':
    main()

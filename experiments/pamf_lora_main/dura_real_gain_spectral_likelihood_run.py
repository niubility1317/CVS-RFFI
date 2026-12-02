"""Fit observation-frequency weights and DURA stage priors on legal source IQ."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main.dura_real_gain_coordinate_prior import SHAPE_WEIGHT
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_spectral_likelihood import (
    BANDS, CG_STEPS, CONSISTENCY_WEIGHT, LORA_EDIT_CAP, LORA_PRIOR_LR, LORA_RATIO_CAP,
    MAX_LOG_PRECISION, PRECISION_LR, SOURCE_PRECISION_WEIGHT, STAGES, STAGE_WEIGHTS,
    WISIG_PRIOR_LR, SpectralLikelihoodRecovery, practical_probe, prior_parameter_groups,
    training_loss,
)


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-spectral-likelihood-s2026121281-r01',
        'wisig': '20261202-phase1-wisig-spectral-likelihood-s2026121289-r01'}
SEEDS = {'lora': 2026121281, 'wisig': 2026121289}
BATCHES = {'lora': 16, 'wisig': 96}
EPOCHS = {'lora': 3, 'wisig': 9}


def expected(dataset):
    lora = dataset == 'lora'
    return dict(shared.detail.expected(dataset), method='spectral_observation_precision_dura',
                seed=SEEDS[dataset], epochs=EPOCHS[dataset], fit_batch=BATCHES[dataset],
                initialization='new_lora_phase_preserving_prior' if lora else 'copy_original_legal_R17_prior',
                precision_and_clean_detail_initialization='fresh', source_observation_storage='host',
                levels=0, phase_closure_weight=SHAPE_WEIGHT,
                low_severity_readout='fitted_detail_around_real_gain' if lora else 'fitted_detail_around_raw',
                practical_stages=STAGES, cg_steps_per_stage=CG_STEPS, likelihood_bands=BANDS,
                trained_posterior_prior_stages=STAGES,
                pre_normalization_max_log_precision=MAX_LOG_PRECISION,
                precision_source_loss_weight=SOURCE_PRECISION_WEIGHT, stage_loss_weights=list(STAGE_WEIGHTS),
                source_pair_consistency_weight=CONSISTENCY_WEIGHT, prior_lr=LORA_PRIOR_LR if lora else WISIG_PRIOR_LR,
                precision_lr=PRECISION_LR, practical_edit_cap=LORA_EDIT_CAP if lora else None,
                likelihood_ratio_cap=LORA_RATIO_CAP if lora else None,
                control='same_weight_unit_observation_precision')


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
        panels.score(args, comparison='unit_observation_precision')
        return
    runtime = read(args.runtime)
    dataset = runtime['dataset']
    if runtime['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected spectral likelihood run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(SpectralLikelihoodRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=panels.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=SpectralLikelihoodRecovery, contract=expected,
                   objective=training_loss, practical_probe=practical_probe, prior_parameter_groups=prior_parameter_groups)


if __name__ == '__main__':
    main()

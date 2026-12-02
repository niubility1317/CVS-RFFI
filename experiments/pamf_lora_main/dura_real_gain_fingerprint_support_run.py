"""Fit DURA and real gains on source IQ in the deployed recognition coordinates."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_spectral_likelihood_run as solver
from experiments.pamf_lora_main.dura_real_gain_fingerprint_support import (
    CLEAN_READOUT_WEIGHT, GEOMETRY_WEIGHT, MOMENT_LAGS, NATIVE_STAGE_WEIGHTS, PSD_WEIGHT,
    READOUT_WEIGHT, SIGNATURE_WEIGHT, SOURCE_REGRET_WEIGHT, SPECTRAL_BANDS, TIME_GROUPS,
    objective_factory,
)
from experiments.pamf_lora_main.dura_real_gain_spectral_likelihood import (
    SpectralLikelihoodRecovery, practical_probe, prior_parameter_groups,
)


base, shared, panels = solver.base, solver.shared, solver.panels
RUNS = {'lora': '20261202-phase1-lora-fingerprint-support-s2026121301-r01',
        'wisig': '20261202-phase1-wisig-fingerprint-support-s2026121309-r01'}
SEEDS = {'lora': 2026121301, 'wisig': 2026121309}


def expected(dataset):
    return dict(solver.expected(dataset), method='native_recognition_input_signature_and_dura',
                seed=SEEDS[dataset],
                loss_aperture='W24_eight_384_plus_48' if dataset == 'lora' else 'native_iq256',
                feature_fft_bands=SPECTRAL_BANDS, feature_time_groups=TIME_GROUPS,
                feature_covariance_lags=list(MOMENT_LAGS), stage_loss_weights=list(NATIVE_STAGE_WEIGHTS),
                readout_loss_weight=READOUT_WEIGHT, signature_loss_weight=SIGNATURE_WEIGHT,
                anchor_regret_weight=SOURCE_REGRET_WEIGHT, source_geometry_weight=GEOMETRY_WEIGHT,
                clean_readout_weight=CLEAN_READOUT_WEIGHT, precision_source_loss_weight=PSD_WEIGHT,
                source_pair_consistency_weight=0.)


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
        raise ValueError('Unexpected fingerprint-support run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(SpectralLikelihoodRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=panels.VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=SpectralLikelihoodRecovery,
                   contract=expected, practical_probe=practical_probe, prior_parameter_groups=prior_parameter_groups,
                   objective_factory=objective_factory)


if __name__ == '__main__':
    main()

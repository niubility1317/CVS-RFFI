"""Fit an anchor-relative two-stage spectral prior on registered source pairs."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_coupled_solve_run as shared
from experiments.pamf_lora_main import dura_real_gain_windowed_prior_run as panels
from experiments.pamf_lora_main.dura_real_gain_inverse_prior import (
    CG_STEPS, COHERENCE_MINIMUM, INITIAL_HEAD_STD, MAX_EDIT, NORMAL_RATIO_CAP, PROPOSAL_WEIGHT,
    STAGES, STAGE_TARGET_LIMIT, TILES, InversePriorRecovery, training_loss,
)
from experiments.pamf_lora_main.dura_real_gain_windowed_prior import BANDS, FFT_SIZE, HOP, MAX_GAIN, MAX_PRIOR


base = shared.base
RUNS = {'lora': '20261202-phase1-lora-r17-inverse-prior-s2026121221-r01',
        'wisig': '20261202-phase1-wisig-r17-inverse-prior-s2026121229-r01'}
SEEDS = {'lora': 2026121221, 'wisig': 2026121229}
VIEWS = panels.VIEWS


def expected(dataset):
    return dict(shared.detail.expected(dataset), method='anchor_relative_inverse_response_prior',
                seed=SEEDS[dataset], initialization='fresh_windowed_prior_no_extra_clean_network',
                source_observation_storage='host', levels=0, phase_closure_lags=[], phase_closure_weight=0.,
                clean_edit_fraction=0., edit_limit=MAX_EDIT, scoped_clean_unchanged=True,
                low_severity_readout='real_gain' if dataset=='lora' else 'direct',
                fft_size=FFT_SIZE, fft_hop=HOP, bands=BANDS, practical_stages=STAGES,
                cg_steps_per_stage=CG_STEPS, prior_gain_limit=MAX_GAIN, prior_rhs_cap=MAX_PRIOR,
                source_alignment_tiles=TILES, normal_ratio_cap=NORMAL_RATIO_CAP, support_floor=COHERENCE_MINIMUM,
                stage_target_limit=STAGE_TARGET_LIMIT, proposal_supervision_weight=PROPOSAL_WEIGHT,
                prior_head_initial_std=INITIAL_HEAD_STD, control='same_weight_unshaped_edit')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub, truth = sub.add_parser('publish'), sub.add_parser('score')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name, required=True, type=Path)
    for name in ('screen','other-screen','output','control-root','historical-root','dataset-root','project'):
        truth.add_argument('--'+name, type=Path, required=name in ('screen','other-screen','output'))
    for action in (pub,truth):
        action.add_argument('--dataset', required=True, choices=tuple(RUNS))
    args = parser.parse_args()
    if args.action == 'publish':
        dataset = args.dataset
        cache = shared.source.registered.coverage.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(shared.prior.screens.RUNS[dataset],),
                     additional_sources=(f'{cache}/fit.json',f'{cache}/legal-source-pairs.pt'))
        return
    if args.action == 'score':
        panels.score(args, comparison='unshaped_edit')
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected inverse-response prior run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, shared.prior.panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapt = partial(InversePriorRecovery, anchor=expected(dataset)['source_anchor'])
        base.predict(rt, fit_contract=expected, receivers=shared.RECEIVERS, counts=shared.COUNTS,
                     views=VIEWS[dataset], adapt=adapt, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        shared.fit(rt, smoke=args.action == 'smoke', architecture=InversePriorRecovery,
                   contract=expected, objective=training_loss, train_detail=False)


if __name__ == '__main__':
    main()

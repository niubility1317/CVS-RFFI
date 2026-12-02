"""Train source-stable native priors and test the previously most degraded receivers."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_spectral_likelihood_run as solver
from experiments.pamf_lora_main.dura_real_gain_expanded_source import MULTIPLIER, reuse_expanded_pairs
from experiments.pamf_lora_main.dura_real_gain_joint_action_prior_run import RUNS as EXTENSION_RUNS
from experiments.pamf_lora_main.dura_real_gain_source_stable_metric import (
    ANCHOR_WEIGHT, CLEAN_WEIGHT, RANK, REGRET_WEIGHT, RIDGE, SCALE_FLOOR, STAGE_WEIGHTS, objective_factory,
)


base, shared, panels = solver.base, solver.shared, solver.panels
RUNS = {'lora': '20261202-phase1-lora-source-stable-metric-s2026121361-r01',
        'wisig': '20261202-phase1-wisig-source-stable-metric-s2026121369-r01'}
SEEDS = {'lora': 2026121361, 'wisig': 2026121369}
EPOCHS = {'lora': 2, 'wisig': 6}
LORA_PANEL = '20261202-diagnostic-lora-rtl4-coordinate-clean-s2026121271-r01'
RECEIVERS = dict(shared.RECEIVERS, lora='rtl_4')
POLICY = dict(receivers=RECEIVERS, counts=shared.COUNTS,
              seeds=dict(shared.POLICY['seeds'], lora=2026121201))
VIEWS = dict(panels.VIEWS, lora=('clean', 'practical_mid_urban'))


def panel(rt):
    dataset = rt['dataset']
    if dataset == 'wisig':
        return shared.prior.panel(rt)
    parent = Path(rt['project']) / 'runs' / LORA_PANEL
    data = read(parent / 'panel.json')
    required = dict(status='FIXED_BEFORE_PREDICTION', dataset=dataset, receiver=RECEIVERS[dataset],
                    count=POLICY['counts'][dataset], seed=POLICY['seeds'][dataset], historic_exposure=True)
    ids = set(data['blind_order_indices'])
    if (any(data.get(k) != v for k, v in required.items()) or len(ids) != required['count']
            or not ids <= set(range(2000)) or read(parent / 'state.json')['status'] != 'PREDICTIONS_FROZEN'):
        raise ValueError('Expected the previously fixed RTL-4 blind order')
    return data


def expected(dataset):
    source = solver.expected(dataset)
    return dict(source, method='source_stable_signature_dura', seed=SEEDS[dataset], epochs=EPOCHS[dataset],
                source_U=MULTIPLIER * source['source_U'], source_per_session=MULTIPLIER * source['source_per_session'],
                expanded_source_bank=EXTENSION_RUNS[dataset], metric_rank=RANK, metric_ridge=RIDGE,
                signature_scale_floor=SCALE_FLOOR, stage_loss_weights=list(STAGE_WEIGHTS),
                source_pair_consistency_weight=0., anchor_regret_weight=REGRET_WEIGHT,
                full_signature_anchor_weight=ANCHOR_WEIGHT, clean_signature_weight=CLEAN_WEIGHT,
                source_metric='within_session_clean_variation_vs_same_packet_practical_error')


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
        extension = EXTENSION_RUNS[dataset]
        history = LORA_PANEL if dataset == 'lora' else shared.prior.screens.RUNS[dataset]
        base.publish(args.repo, args.output, args.context, args.ssh_config, dataset, runner=__spec__.name,
                     runs_by_dataset=RUNS, panel_history=(history,),
                     additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt',
                                         f'{extension}/expanded-source.json', f'{extension}/new-source-pairs.pt'))
        return
    if args.action == 'score':
        panels.score(args, comparison='unit_observation_precision', policy=POLICY, view_sets=VIEWS,
                     require_original_anchor=args.dataset == 'wisig')
        return
    runtime = read(args.runtime)
    dataset = runtime['dataset']
    if runtime['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected source stable metric run')
    proof = expected(dataset)
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, runtime, __spec__.name, panel, gpu_index=shared.GPUS[dataset],
                   minimum_free_mib=shared.MINIMUM_FREE_MIB[dataset])
    elif args.action == 'predict':
        adapter = partial(solver.SpectralLikelihoodRecovery, anchor=proof['source_anchor'])
        base.predict(runtime, fit_contract=expected, receivers=RECEIVERS, counts=POLICY['counts'],
                     views=VIEWS[dataset], adapt=adapter, routing=shared.ROUTING, screen_anchor='posterior')
    else:
        factory = partial(objective_factory, sessions=proof['source_sessions'], device=base.DEVICE)
        loader = partial(reuse_expanded_pairs, extension_runs=EXTENSION_RUNS)
        shared.fit(runtime, smoke=args.action == 'smoke', architecture=solver.SpectralLikelihoodRecovery,
                   contract=expected, objective_factory=factory, practical_probe=solver.practical_probe,
                   pair_loader=loader, prior_parameter_groups=solver.prior_parameter_groups)


if __name__ == '__main__':
    main()

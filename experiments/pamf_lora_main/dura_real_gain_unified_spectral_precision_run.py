"""Fit and evaluate real-gain-conditioned MAP prior precision."""

import argparse
from pathlib import Path

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main.dura_real_gain_unified_spectral_precision import SpectralPriorFusion


RUNS = {'lora': '20261201-phase1-lora-unified-spectral-precision-s2026120321-r01',
        'wisig': '20261201-phase1-wisig-unified-spectral-precision-s2026120329-r01'}
SEEDS = {'lora': 2026120321, 'wisig': 2026120329}
RECEIVERS = {'lora': 'rtl_2', 'wisig': '14-7'}
COUNTS = {'lora': 500, 'wisig': 1200}
STEPS = {'lora': 720, 'wisig': 960}
GPUS = {'lora': 5, 'wisig': 7}
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)
LORA_PREVIOUS = ('20261128-phase1-lora-spectral-route-replicate-s2026114217-r01',
                 '20261130-phase1-lora-spectral-anchor-prior-s2026115417-r01')


def history(dataset):
    return LORA_PREVIOUS if dataset == 'lora' else (*paired.history(dataset), paired.RUNS[dataset])


def select_panel(rt):
    if rt['dataset'] == 'wisig':
        from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as panels

        return panels.select_panel(rt, **POLICY, wisig_previous=history('wisig'), wisig_exposed=20400)
    return select_lora_panel(rt, receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS,
                             excluded=LORA_PREVIOUS)


def select_lora_panel(rt, *, receivers, counts, seeds, excluded):
    root = Path(rt['project'])/'runs'
    receiver, count, seed = receivers['lora'], counts['lora'], seeds['lora']
    eligible = set(range(2000))
    for name, expected_count in zip(excluded, (300, 1200), strict=True):
        panel = read(root/name/'panel.json')
        ids = set(panel['blind_order_indices'])
        if panel['receiver'] != receiver or len(ids) != expected_count or not ids <= eligible:
            raise ValueError('Expected the disjoint registered LoRa receiver exclusions')
        eligible.difference_update(ids)
    if len(eligible) != count:
        raise ValueError('Unexpected LoRa complement capacity')
    rows = np.random.default_rng(seed).permutation(sorted(eligible)).tolist()
    return dict(status='FIXED_BEFORE_PREDICTION', dataset='lora', receiver=receiver, count=count,
                seed=seed, blind_order_indices=rows, historic_exposure=True, excluded_panels=list(excluded))


def expected(dataset):
    return dict(paired.expected(dataset), method='unified_spectral_map_prior_precision', seed=SEEDS[dataset],
                steps=STEPS[dataset], trainable=['spectral_response_head','R17_all_priors'],
                routing='fixed_raw_protection', prior_precision_range=[.5, 2.], real_gain_range=[.9, 1.1])


def training_setup(original):
    model = SpectralPriorFusion(original).to(base.DEVICE).eval()
    return model, ((model.head, 5e-4), (original.physical.priors, 2.5e-5))


def branch_pair(model, received):
    local, posterior, _, _ = model.branches(received)
    return local, posterior


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime', type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        base.publish(args.repo,args.output,args.context,args.ssh_config,args.dataset,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=history(args.dataset))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id'] != RUNS[dataset]:
        raise ValueError('Unexpected unified spectral prior precision run')
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,select_panel,gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,adapt=SpectralPriorFusion)
    else:
        paired.fit(rt,smoke=args.action=='smoke',fit_contract=expected,training_setup=training_setup,
                   branch_pair=branch_pair)


if __name__ == '__main__':
    main()

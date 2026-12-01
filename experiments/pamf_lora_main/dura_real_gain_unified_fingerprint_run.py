"""Fit shared projected output with source-centered frozen fingerprint supervision."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint as fingerprint
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main import dura_real_gain_unified_projected_output_run as projected
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage_run as coverage
from experiments.pamf_lora_main.dura_real_gain_unified_projected_output import ProjectedOutput


RUNS = {'lora':'20261201-phase1-lora-unified-fingerprint-s2026120381-r01',
        'wisig':'20261201-phase1-wisig-unified-fingerprint-s2026120389-r01'}
SEEDS = {'lora':2026120381, 'wisig':2026120389}
RECEIVERS = {'lora':'rtl_6', 'wisig':'index-7'}
COUNTS = {'lora':400, 'wisig':1200}
STEPS = {'lora':1000, 'wisig':1080}
GPUS = {'lora':5, 'wisig':6}
POLICY = dict(receivers=RECEIVERS,counts=COUNTS,seeds=SEEDS)
LORA_PANELS = ('20261128-phase1-lora-dual-mix-replicate-s2026114617-r01',
               '20261130-phase1-lora-crossfit-blocks-s2026115137-r01')
WISIG_RX_INDEX = 7


def select_panel(rt):
    dataset = rt['dataset']
    root = Path(rt['project'])/'runs'
    receiver,count,seed = RECEIVERS[dataset],COUNTS[dataset],SEEDS[dataset]
    rng = np.random.default_rng(seed)
    if dataset=='lora':
        eligible = set(range(2000))
        for name,size in zip(LORA_PANELS,(600,1000),strict=True):
            prior = read(root/name/'panel.json')
            ids = set(prior['blind_order_indices'])
            if prior['receiver']!=receiver or len(ids)!=size or not ids<=eligible:
                raise ValueError('Expected the registered disjoint RTL-6 exclusions')
            eligible.difference_update(ids)
        if len(eligible)!=count:
            raise ValueError('Unexpected RTL-6 complement count')
        selection = dict(blind_order_indices=rng.permutation(sorted(eligible)).tolist(),
                         excluded_panels=list(LORA_PANELS))
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
        from experiments.pamf_lora_main.dura_real_gain_phase_average import WISIG_ROLE, receiver_indices

        role = read(root/WISIG_ROLE)
        if role['count']!=126000 or role['target_rxs']!=[0,2,5,7,9,10,11]:
            raise ValueError('Expected matching WiSig Main receiver and role identity')
        ids = np.load(root/REFERENCE/'physical_ids.npy',allow_pickle=False)
        rows = rng.choice(receiver_indices(ids,WISIG_RX_INDEX),count,replace=False)
        selection = dict(physical_ids=ids[rows].tolist(),reference_indices=rows.tolist(),receiver_index=WISIG_RX_INDEX)
    return dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,receiver=receiver,count=count,
                seed=seed,historic_exposure=True,**selection)


def expected(dataset):
    return dict(coverage.expected(dataset),method='unified_source_centered_fingerprint',
                seed=SEEDS[dataset],steps=STEPS[dataset],frozen_feature_target=True,
                soft_pairwise_margin=False,source_pairs_run=coverage.RUNS[dataset],
                feature_loss_weight=fingerprint.FEATURE_WEIGHT,nuisance_rank_max=fingerprint.RANK)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','smoke','fit','predict'):
        sub.add_parser(name).add_argument('runtime',type=Path)
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = parser.parse_args()
    if args.action=='publish':
        dataset = args.dataset
        source = PurePosixPath(coverage.RUNS[dataset])
        handles = (str(source/'legal-source-pairs.pt'), str(source/'fit.json'))
        if dataset=='wisig':
            from experiments.pamf_lora_main.dura_real_gain_phase_average import WISIG_ROLE

            handles += (WISIG_ROLE,)
        base.publish(args.repo,args.output,args.context,args.ssh_config,dataset,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=LORA_PANELS if dataset=='lora' else (),
                     additional_sources=handles)
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id']!=RUNS[dataset]:
        raise ValueError('Unexpected frozen fingerprint fusion run')
    anchor = projected.ANCHORS[dataset]
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,select_panel,gpu_index=GPUS[dataset])
    elif args.action=='predict':
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,
                     adapt=partial(ProjectedOutput,anchor=anchor),routing=projected.ROUTING)
    else:
        paired.fit(rt,smoke=args.action=='smoke',fit_contract=expected,
                   training_setup=partial(projected.training_setup,anchor=anchor),branch_pair=projected.branch_pair,
                   check_initial=partial(projected.check_initial,dataset=dataset),
                   prepare_source=fingerprint.prepare_cache,batch_sizes=coverage.BATCH,
                   teacher_factory=fingerprint.source_teacher,training_readout=fingerprint.training_readout)


if __name__=='__main__':
    main()

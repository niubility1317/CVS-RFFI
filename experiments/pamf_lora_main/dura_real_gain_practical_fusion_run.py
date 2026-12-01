"""Train the observation-conditional restoration on two matched Practical views."""

import argparse
from functools import partial
from pathlib import Path, PurePosixPath

import numpy as np

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint as fingerprint
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint_run as prior
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as source
from experiments.pamf_lora_main import dura_real_gain_multifamily_fusion_run as multifamily
from experiments.pamf_lora_main.dura_real_gain_multifamily_fusion import MultichannelFusion


RUNS = {'lora':'20261201-phase1-lora-practical-fusion-s2026120441-r01',
        'wisig':'20261201-phase1-wisig-practical-fusion-s2026120449-r01'}
SEEDS = {'lora':2026120441, 'wisig':2026120449}
STEPS = 960
RECEIVERS = prior.RECEIVERS
COUNTS = prior.COUNTS
SCREEN_SEEDS = {'lora':prior.SEEDS['lora'], 'wisig':SEEDS['wisig']}
POLICY = dict(receivers=RECEIVERS,counts=COUNTS,seeds=SCREEN_SEEDS)
GPUS = {'lora':1, 'wisig':3}


def history(dataset):
    if dataset=='lora':
        return (prior.RUNS[dataset],)
    from experiments.pamf_lora_main import dura_real_gain_cross_channel_screen as cross

    return prior.RUNS[dataset],cross.RUNS[dataset]


def panel(rt):
    dataset = rt['dataset']
    root = Path(rt['project'])/'runs'
    old = read(root/prior.RUNS[dataset]/'panel.json')
    receiver,count,seed = RECEIVERS[dataset],COUNTS[dataset],SCREEN_SEEDS[dataset]
    if (old['receiver'],old['count'],old['seed'],old['status'])!=(
            receiver,count,prior.SEEDS[dataset],'FIXED_BEFORE_PREDICTION'):
        raise ValueError('Expected known registered Practical panel identity')
    if dataset=='lora':
        return old
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    ids = np.load(root/REFERENCE/'physical_ids.npy',allow_pickle=False)
    other = read(root/history(dataset)[-1]/'panel.json')
    excluded = set(old['physical_ids'])|set(other['physical_ids'])
    rows = receiver_indices(ids,prior.WISIG_RX_INDEX)
    eligible = rows[~np.isin(ids[rows],tuple(excluded))]
    if other['receiver']!=receiver or len(excluded)!=1400 or len(eligible)!=22600:
        raise ValueError('Expected the unused complement of the two fixed WiSig panels')
    chosen = np.random.default_rng(seed).choice(eligible,count,replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION',dataset=dataset,receiver=receiver,count=count,seed=seed,
                historic_exposure=True,physical_ids=ids[chosen].tolist(),reference_indices=chosen.tolist(),
                excluded_panels=list(history(dataset)))


def expected(dataset):
    return dict(multifamily.expected(dataset),method='unified_practical_conditional_fusion',
                seed=SEEDS[dataset],steps=STEPS,training_families=1,novel_source_namespace=source.NAMESPACE,
                clean_raw_logit_kl_weight=3.,clean_raw_soft_margin_weight=.5)


def source_objective(waves, scores, clean_logits, old_iq, old_logits, *, anchor):
    value = multifamily.source_objective(waves,scores,clean_logits,old_iq,old_logits,anchor=anchor)
    idx = 0 if anchor=='real_gain' else 1
    clean_output = scores[2,idx]
    return (value + 3.*base.risk(clean_logits,clean_output).mean()
            + .5*source.soft_order_margin(clean_output,clean_logits).mean())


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
        cache = PurePosixPath(prior.coverage.RUNS[dataset])
        base.publish(args.repo,args.output,args.context,args.ssh_config,dataset,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=history(dataset),
                     additional_sources=(str(cache/'legal-source-pairs.pt'),str(cache/'fit.json')))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id']!=RUNS[dataset]:
        raise ValueError('Unexpected Practical-focused fusion run')
    anchor = prior.projected.ANCHORS[dataset]
    if args.action=='dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,panel,gpu_index=GPUS[dataset])
    elif args.action=='predict':
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,
                     adapt=partial(MultichannelFusion,anchor=anchor),routing=prior.projected.ROUTING)
    else:
        paired.fit(rt,smoke=args.action=='smoke',fit_contract=expected,
                   training_setup=partial(multifamily.training_setup,anchor=anchor),
                   branch_pair=prior.projected.branch_pair,
                   objective=partial(source_objective,anchor=anchor),
                   check_initial=partial(multifamily.check_initial,dataset=dataset),
                   prepare_source=fingerprint.prepare_cache,batch_sizes=prior.coverage.BATCH)


if __name__=='__main__':
    main()

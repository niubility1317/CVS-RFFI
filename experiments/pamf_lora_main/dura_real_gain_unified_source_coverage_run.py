"""Train the projected native output with balanced source sessions and soft margins."""

import argparse
from functools import partial
from pathlib import Path

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main import dura_real_gain_unified_projected_output_run as projected
from experiments.pamf_lora_main import dura_real_gain_unified_source_coverage as coverage
from experiments.pamf_lora_main.dura_real_gain_unified_projected_output import ProjectedOutput


RUNS = {'lora':'20261201-phase1-lora-unified-source-coverage-s2026120361-r01',
        'wisig':'20261201-phase1-wisig-unified-source-coverage-s2026120369-r01'}
SEEDS = {'lora':2026120361, 'wisig':2026120369}
RECEIVERS = {'lora':'rtl_3', 'wisig':'14-7'}
COUNTS = {'lora':500, 'wisig':1200}
SESSION_COUNTS = {'lora':5, 'wisig':15}
PER_SESSION = {'lora':768, 'wisig':432}
STEPS = {'lora':1000, 'wisig':1080}
BATCH = {'lora':4, 'wisig':15}
GPUS = {'lora':5, 'wisig':7}
POLICY = dict(receivers=RECEIVERS,counts=COUNTS,seeds=SEEDS)
LORA_PREVIOUS = ('20261128-phase1-lora-group-clip-replicate-s2026114321-r01',
                 '20261130-phase1-lora-native-conditioned-gain-s2026115441-r01')


def history(dataset):
    return LORA_PREVIOUS if dataset=='lora' else (*projected.history(dataset),projected.RUNS[dataset])


def select_panel(rt):
    if rt['dataset']=='wisig':
        from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as panels

        return panels.select_panel(rt,**POLICY,wisig_previous=history('wisig'),wisig_exposed=22800)
    from experiments.pamf_lora_main import dura_real_gain_unified_spectral_precision_run as panels

    return panels.select_lora_panel(rt,**POLICY,excluded=LORA_PREVIOUS)


def expected(dataset):
    return dict(projected.expected(dataset),method='unified_session_balanced_projected_native_output',
                seed=SEEDS[dataset],steps=STEPS[dataset],source_sessions=SESSION_COUNTS[dataset],
                source_per_session=PER_SESSION[dataset],source_U=SESSION_COUNTS[dataset]*PER_SESSION[dataset],
                reserved_old_source_u_panels=True,soft_pairwise_margin=True,
                novel_source_namespace=coverage.NAMESPACE)


def source_objective(wave, scores, clean_logits, old_iq, old_logits, *, anchor):
    base_loss = projected.source_objective(wave,scores,clean_logits,old_iq,old_logits,anchor=anchor)
    index = 0 if anchor=='real_gain' else 1
    difficult = coverage.soft_order_margin(scores[:2,index],clean_logits).amax(0).mean()
    clean_keep = coverage.soft_order_margin(scores[2,index],old_logits[2,index]).mean()
    return base_loss + .35*difficult + .75*clean_keep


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
        base.publish(args.repo,args.output,args.context,args.ssh_config,args.dataset,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=history(args.dataset))
        return
    rt = read(args.runtime)
    dataset = rt['dataset']
    if rt['run_id']!=RUNS[dataset]:
        raise ValueError('Unexpected balanced native fusion run')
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
                   objective=partial(source_objective,anchor=anchor),
                   check_initial=partial(projected.check_initial,dataset=dataset),
                   prepare_source=coverage.prepare_source,batch_sizes=BATCH)


if __name__=='__main__':
    main()

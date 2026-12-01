"""Train and screen the native output constrained by estimated channel consistency."""

import argparse
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_paired_prior as paired
from experiments.pamf_lora_main import dura_real_gain_unified_spectral_precision_run as previous
from experiments.pamf_lora_main.dura_real_gain_unified_projected_output import (
    EDIT_BUDGET,
    NOISE_BUDGET,
    ProjectedOutput,
)


RUNS = {'lora': '20261201-phase1-lora-unified-projected-output-s2026120341-r01',
        'wisig': '20261201-phase1-wisig-unified-projected-output-s2026120349-r01'}
SEEDS = {'lora': 2026120341, 'wisig': 2026120349}
RECEIVERS = {'lora': 'n210_3', 'wisig': '14-7'}
COUNTS = {'lora': 500, 'wisig': 1200}
STEPS = {'lora': 680, 'wisig': 1080}
GPUS = {'lora': 5, 'wisig': 7}
# Frozen source-only anchor ranking in the independently paired source run.
ANCHORS = {'lora': 'real_gain', 'wisig': 'posterior'}
ROUTING = 'channel_projected'
POLICY = dict(receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS)
LORA_PREVIOUS = ('20261128-phase1-lora-class-balanced-replicate-s2026114161-r01',
                 '20261130-phase1-lora-spectral-likelihood-s2026115361-r01')


def history(dataset):
    return LORA_PREVIOUS if dataset == 'lora' else (*previous.history(dataset), previous.RUNS[dataset])


def select_panel(rt):
    if rt['dataset'] == 'wisig':
        from experiments.pamf_lora_main import dura_real_gain_spectral_prior_run as panels

        return panels.select_panel(rt, **POLICY, wisig_previous=history('wisig'), wisig_exposed=21600)
    from experiments.pamf_lora_main import dura_real_gain_unified_spectral_precision_run as panels

    return panels.select_lora_panel(rt, receivers=RECEIVERS, counts=COUNTS, seeds=SEEDS,
                                    excluded=LORA_PREVIOUS)


def expected(dataset):
    return dict(paired.expected(dataset), method='unified_projected_native_output', seed=SEEDS[dataset],
                steps=STEPS[dataset], trainable=['projected_real_gain_head','R17_all_priors'],
                routing=ROUTING, source_anchor=ANCHORS[dataset], source_anchor_ranking=paired.RUNS[dataset],
                relative_edit_budget=EDIT_BUDGET, relative_noise_allowance=NOISE_BUDGET)


def training_setup(original, *, anchor):
    model = ProjectedOutput(original, anchor).to(base.DEVICE).eval()
    return model, ((model.head, 4e-4),(original.physical.priors, 2.5e-5))


@torch.no_grad()
def check_initial(model, received, *, dataset):
    _, local, physical, _ = base.native_parts(model.original, received, dataset)
    out, _, _, step = base.native_parts(model, received, dataset, routing=ROUTING)
    torch.testing.assert_close(out, local if model.anchor=='real_gain' else physical, rtol=0, atol=0)
    torch.testing.assert_close(step, torch.ones_like(step), rtol=0, atol=0)


def branch_pair(model, received):
    output, local, physical, _ = model.recover(received)
    return (output,physical) if model.anchor=='real_gain' else (local,output)


def source_objective(wave, scores, clean_logits, old_iq, old_logits, *, anchor):
    index = 0 if anchor=='real_gain' else 1
    strength = slice(index,index+1)
    support = slice(1-index,2-index)

    def endpoint_loss(branch):
        return paired.loss_on_views(wave[:,branch],scores[:,branch],clean_logits,
                                    old_iq[branch],old_logits[:,branch])
    return endpoint_loss(strength) + .20 * endpoint_loss(support)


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
        raise ValueError('Unexpected native projected output run')
    anchor = ANCHORS[dataset]
    if args.action == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime,rt,__spec__.name,select_panel,gpu_index=GPUS[dataset])
    elif args.action == 'predict':
        base.predict(rt,fit_contract=expected,receivers=RECEIVERS,counts=COUNTS,
                     adapt=partial(ProjectedOutput,anchor=anchor),routing=ROUTING)
    else:
        paired.fit(rt,smoke=args.action=='smoke',fit_contract=expected,branch_pair=branch_pair,
                   training_setup=partial(training_setup,anchor=anchor),
                   objective=partial(source_objective,anchor=anchor),
                   check_initial=partial(check_initial,dataset=dataset))


if __name__ == '__main__':
    main()

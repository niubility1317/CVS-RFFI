"""Improve the shared native MAP using source pseudo-class repair and retention."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import unified_compound_views as comparison
from experiments.pamf_lora_main import unified_corrective_map as wave


RUN = f'20261201-phase1-unified-classwise-distillation-s{wave.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.unified_classwise_distillation'
PANEL = base.ScreenPanel(RUN, 'unified_classwise_distillation', 2026120421, 'rtl_2', 200,
    exclude_wisig_runs=(*comparison.PANEL.exclude_wisig_runs, comparison.RUN), wisig_rx='8-8',
    wisig_blind=5200, wisig_split='cross_both',
    comparisons=('original_raw_protection', 'standard_pair_map', 'classwise_map_unit_gain'))
WEIGHT, TEMPERATURE, GROUP_TEMPERATURE = .5, 2., .25


def classwise_risk(loss, labels, eligible, classes):
    membership = F.one_hot(labels, num_classes=classes).to(loss.dtype)*eligible[:, None]
    counts = membership.sum(0)
    per_class = (membership*loss[:, None]).sum(0)/counts.clamp_min(1)
    present = counts>0
    ranking = (per_class.detach()/GROUP_TEMPERATURE).masked_fill(~present, -1e4)
    uniform = present.to(loss.dtype)/present.sum().clamp_min(1)
    weights = .5*(uniform+ranking.softmax(-1)*present)
    return (per_class*weights).sum()


def source_decision_loss(logits, clean_teacher, anchors, labels, accepted, baseline, quiet):
    repair = accepted & ~quiet & (baseline<=0)
    retain = accepted & (quiet | (baseline>0))
    teacher = torch.where(repair[:, None], clean_teacher, anchors).detach()
    target = (teacher/TEMPERATURE).log_softmax(-1)
    after = (logits/TEMPERATURE).log_softmax(-1)
    divergence = F.kl_div(after, target, reduction='none', log_target=True).sum(-1)*TEMPERATURE**2
    recovery = classwise_risk(divergence, labels, repair, logits.shape[-1])
    preservation = classwise_risk(divergence, labels, retain, logits.shape[-1])
    return WEIGHT*(recovery+preservation)/2


def fixed_proof(dataset):
    return dict(wave.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL.seed,
                decision_objective='soft clean teacher for disturbed anchor errors; frozen anchor distillation for retained packets; source pseudo-class tail weighting',
                decision_weight=WEIGHT, decision_temperature=TEMPERATURE,
                group_temperature=GROUP_TEMPERATURE, comparison_training_run=wave.RUN,
                reference_weights_used_in_training=False)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered classwise-distillation worker')
    numerical_policy()
    if phase=='fit':
        wave.dualview.fit(rt, dataset, binder=wave.bind, encoder=wave.encode, proof_factory=fixed_proof,
                          pair_policy=wave.correctable.pair_policy, decision_objective=source_decision_loss)
    else:
        comparison.predict(rt, dataset, panel=PANEL, proof_factory=fixed_proof)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    parents = (wave.PARENT, wave.ANCHOR, *PANEL.exclude_wisig_runs)
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, parents,
                             wisig_gpu=wisig_gpu, fast_lora=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('dispatch').add_argument('runtime', type=Path)
    row = sub.add_parser('worker')
    row.add_argument('runtime', type=Path)
    row.add_argument('dataset', choices=tuple(base.ROWS))
    row.add_argument('phase', choices=('fit', 'predict'))
    launch = sub.add_parser('publish')
    for option in ('repo', 'output', 'context', 'ssh-config'):
        launch.add_argument('--'+option, type=Path, required=True)
    for option in ('gpu', 'wisig-gpu'):
        launch.add_argument('--'+option, type=int, required=True)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'publish':publish}[args.pop('command')](**args)


if __name__=='__main__':
    main()

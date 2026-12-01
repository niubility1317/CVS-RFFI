"""Concentrate source distillation on independently disturbed, correctable pairs."""

import argparse
import os
from pathlib import Path

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_dualview_prior_gain as dualview
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main import shared_terminal_prior_gain as terminal


SEED = dualview.SEED
PRIORITY_SEED = 2026120257
PANEL_SEED = 2026120259
MIN_TEACHER_CONFIDENCE = .80
REPEAT_LIMIT = 3
RUN = f'20261201-phase1-shared-correctable-prior-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_correctable_prior_gain'
PANEL = base.ScreenPanel(RUN, 'correctable_prior_gain', PANEL_SEED, 'rtl_9', 200,
    exclude_wisig_runs=(*terminal.PANEL.exclude_wisig_runs, terminal.RUN),
    wisig_rx='8-8', wisig_blind=7200, comparisons=('ungained_correctable_prior',))


def correctable_pairs(anchor_a, anchor_b, margin_a, margin_b):
    confident_a = anchor_a.softmax(-1).amax(-1)>=MIN_TEACHER_CONFIDENCE
    confident_b = anchor_b.softmax(-1).amax(-1)>=MIN_TEACHER_CONFIDENCE
    correct_a = (margin_a>0) & confident_a
    correct_b = (margin_b>0) & confident_b
    return (correct_a & (margin_b<0)) | (correct_b & (margin_a<0))


def prioritize_draws(draws, groups, labels, eligible, generator):
    """Keep the original class quota and cap duplicate priority inserts."""
    selected = draws.clone()
    drawn_labels = labels[draws]
    drawn_eligible = eligible[draws]
    counts, inserts, unique = [], [], []
    for label, group in enumerate(groups):
        pool = group[eligible[group]]
        class_draws = drawn_labels==label
        slots = (class_draws & ~drawn_eligible).nonzero().flatten()
        capped_pool = pool.repeat(REPEAT_LIMIT)
        count = min(int(class_draws.sum())//3, len(slots), len(capped_pool))
        rows = capped_pool[torch.randperm(len(capped_pool), device=labels.device, generator=generator)[:count]]
        positions = slots[torch.randperm(len(slots), device=labels.device, generator=generator)[:count]]
        selected[positions] = rows
        counts.append(len(pool))
        inserts.append(count)
        unique.append(rows.unique().numel())
    proof = dict(correctable_source_pairs_by_pseudo_class=counts,
                 priority_inserts_by_pseudo_class=inserts, unique_priority_sources_by_pseudo_class=unique,
                 correctable_natural_draws=int(drawn_eligible.sum()))
    return selected, proof


def pair_policy(draws, groups, label, anchors_a, anchors_b, margin_a, margin_b):
    eligible = correctable_pairs(anchors_a, anchors_b, margin_a, margin_b)
    generator = torch.Generator(device=label.device).manual_seed(PRIORITY_SEED)
    selected, proof = prioritize_draws(draws, groups, label, eligible, generator)
    return selected, eligible.to(margin_a.dtype), proof


def fixed_proof(dataset):
    return dict(dualview.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL_SEED,
                sampling='same pseudo-class quotas with up to one third known-correctable paired inserts',
                priority_sampling_seed=PRIORITY_SEED, priority_repeats_per_source=REPEAT_LIMIT,
                confidence_min=MIN_TEACHER_CONFIDENCE,
                consistency='only a >=0.80-confident correct frozen anchor guides an incorrect same-packet view')


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered correctable-pair row and GPU')
    numerical_policy()
    if phase=='fit':
        dualview.fit(rt, dataset, proof_factory=fixed_proof, pair_policy=pair_policy)
    else:
        inline.predict_on_panel(rt, dataset, PANEL, fixed_proof)


def dispatch(runtime):
    learned.dispatch_pipeline(runtime, (RUN,), MODULE)


def publish(repo, output, context, ssh_config, gpu, wisig_gpu):
    learned.publish_pipeline(repo, output, context, ssh_config, gpu, RUN, MODULE, PANEL.exclude_wisig_runs,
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

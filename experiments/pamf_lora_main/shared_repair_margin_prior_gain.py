"""Train the shared prior with paired margin repair and retention."""

import argparse
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import shared_correctable_prior_gain as correctable
from experiments.pamf_lora_main import shared_dualview_prior_gain as dualview
from experiments.pamf_lora_main import shared_gain_subspace as base
from experiments.pamf_lora_main import shared_inline_prior_gain as inline
from experiments.pamf_lora_main import shared_learned_physical_gain as learned
from experiments.pamf_lora_main.shared_spectral_retention import margin


SEED = dualview.SEED
PANEL_SEED = 2026120281
RUN = f'20261201-phase1-shared-repair-margin-prior-gain-s{SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_repair_margin_prior_gain'
PANEL = base.ScreenPanel(RUN, 'repair_margin_prior_gain', PANEL_SEED, 'rtl_8', 200,
    wisig_rx='8-8', wisig_blind=5200, wisig_split='cross_both', comparisons=('ungained_repair_margin_prior',))
WEAK_TARGET = .50
STRONG_CAP = 2.
RETENTION_WEIGHT = 2.
TEMPERATURE = .25


def pair_margin_loss(candidate_a, candidate_b, label, baseline_a, baseline_b, weight):
    candidate_margin_a = margin(candidate_a, label)
    candidate_margin_b = margin(candidate_b, label)
    stronger_a = baseline_a>baseline_b
    strong = torch.where(stronger_a, candidate_margin_a, candidate_margin_b)
    weak = torch.where(stronger_a, candidate_margin_b, candidate_margin_a)
    strong_reference = torch.maximum(baseline_a, baseline_b).detach().clamp(max=STRONG_CAP)
    repair = TEMPERATURE*F.softplus((WEAK_TARGET-weak)/TEMPERATURE)
    retention = F.relu(strong_reference-strong)
    return ((repair+RETENTION_WEIGHT*retention)*weight.detach()).mean()


def fixed_proof(dataset):
    return dict(correctable.fixed_proof(dataset), run_id=RUN, target_panel_seed=PANEL_SEED,
                consistency='source wrong-view margin repair plus strong-view margin preservation',
                weak_margin_target=WEAK_TARGET, strong_reference_cap=STRONG_CAP,
                strong_retention_weight=RETENTION_WEIGHT, pair_margin_temperature=TEMPERATURE)


def worker(runtime, dataset, phase):
    rt = read(runtime)
    if rt['run_id']!=RUN or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(rt['gpu_by_dataset'][dataset]):
        raise ValueError('Expected the preregistered paired-margin row and GPU')
    numerical_policy()
    if phase=='fit':
        dualview.fit(rt, dataset, proof_factory=fixed_proof, pair_policy=correctable.pair_policy,
                     pair_objective=pair_margin_loss)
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

"""Fit one shared multiscale correction to the last two legal R17 priors."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_echo_identity_run as earlier
from experiments.pamf_lora_main import dura_real_gain_supervised_front_run as priority
from experiments.pamf_reception_restore.models import Core
from experiments.pamf_restoration.models import zero_output


DATASET = earlier.DATASET
RUNS = {DATASET: '20261202-phase1-wisig-late-shared-prior-s2026121489-r01'}
PANEL_SEED, PANEL_COUNT, RECEIVER_INDEX = 2026121489, 800, 2
GPU = 5
PRIOR_STAGES = (1, 2)
PRIOR_WIDTHS = (12, 16, 28, 40)
CORRECTION_LIMIT, CORRECTION_LR = .75, 8e-4
POLICY = dict(priority.POLICY, seeds=dict(priority.POLICY['seeds'], wisig=PANEL_SEED),
              counts=dict(priority.POLICY['counts'], wisig=PANEL_COUNT))
EXCLUDED_PANELS = (earlier.RUNS[DATASET], priority.RUNS[DATASET])
ABLATIONS = dict(earlier.ABLATIONS, without_shared_prior='no_shared_prior_', source_budget='source_budget_')


class SharedLatePriorRecovery(earlier.EchoIdentityRecovery):
    def __init__(self, original, anchor):
        super().__init__(original, anchor)
        self.shared_late_prior = Core(incoming=9, widths=PRIOR_WIDTHS)

    def prior_proposal(self, prior, features, stage):
        original = super().prior_proposal(prior, features, stage)
        if stage in PRIOR_STAGES:
            return original + CORRECTION_LIMIT * self.shared_late_prior(features).tanh()
        return original


def expected(dataset):
    source = earlier.expected(dataset)
    return dict(source, method='shared_multiscale_late_R17_prior_correction',
                shared_prior_stages=[stage + 1 for stage in PRIOR_STAGES], shared_prior_widths=list(PRIOR_WIDTHS),
                shared_prior_initialization='new_multiscale_core_with_zero_output',
                shared_prior_limit=CORRECTION_LIMIT, shared_prior_lr=CORRECTION_LR,
                trainable=[*source['trainable'], 'shared_multiscale_late_prior'])


def panel(rt, *, excluded_panels=EXCLUDED_PANELS, excluded_count=1200,
          count=PANEL_COUNT, seed=PANEL_SEED):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
    from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

    runs = Path(rt['project']) / 'runs'
    ids = np.load(runs / REFERENCE / 'physical_ids.npy', allow_pickle=False)
    cohort = receiver_indices(ids, RECEIVER_INDEX)
    excluded = []
    for name in excluded_panels:
        prior = read(runs / name / 'panel.json')
        positions = np.asarray(prior['reference_indices'], dtype=np.int64)
        if (prior['status'] != 'FIXED_BEFORE_PREDICTION' or len(positions) != prior['count']
                or not np.isin(positions, cohort).all() or ids[positions].tolist() != prior['physical_ids']):
            raise ValueError('Expected the registered earlier 14-7 panel order')
        excluded.extend(positions.tolist())
    if len(excluded) != excluded_count or len(set(excluded)) != excluded_count:
        raise ValueError('Unexpected count or overlapping earlier 14-7 panels')
    pool = np.setdiff1d(cohort, excluded)
    chosen = np.random.default_rng(seed).choice(pool, count, replace=False)
    return dict(status='FIXED_BEFORE_PREDICTION', dataset=DATASET, receiver=POLICY['receivers'][DATASET],
                count=count, seed=seed, historic_exposure=True, excluded_panels=list(excluded_panels),
                excluded_physical_count=len(excluded), reference_indices=chosen.tolist(), physical_ids=ids[chosen].tolist())


def fit(rt, *, smoke):
    source = earlier.source
    earlier.echo.previous.fit(rt, smoke=smoke, anchor=expected(DATASET)['source_anchor'],
                              architecture=SharedLatePriorRecovery, fit_contract=expected,
                              smoke_check=earlier.check_initial, prior_learning_rate=source.base_run.PRIOR_LR,
                              training_endpoints=source.base_run.training_endpoints,
                              training_readout=source.objective.training_readout,
                              extra_groups=lambda m: ((m.echo_dose, earlier.ECHO_LR),
                                                      (m.shared_late_prior, CORRECTION_LR)),
                              batch_sizes=None if smoke else source.BATCH)


def without_shared_prior(candidate):
    control = deepcopy(candidate)
    zero_output(control.shared_late_prior.out)
    return control


def budget_control(candidate, *, project):
    root = Path(project) / 'runs' / earlier.RUNS[DATASET]
    proof = read(root / 'fit.json')
    weights = torch.load(root / 'model.pt', map_location=earlier.base.DEVICE, weights_only=True)
    if weights['proof'] != proof or any(proof.get(k) != v for k, v in earlier.expected(DATASET).items()):
        raise ValueError('Expected the matched 600-step control trained on the same legal source')
    model = earlier.EchoIdentityRecovery(deepcopy(candidate.original), proof['source_anchor']).to(earlier.base.DEVICE)
    model.load_state_dict(weights['model'], strict=True)
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='stage', required=True)
    for stage in ('dispatch', 'smoke', 'fit', 'predict'):
        actions.add_parser(stage).add_argument('runtime', type=Path)
    publish = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = actions.add_parser('score')
    for name in ('screen', 'output', 'project'):
        truth.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.stage == 'score':
        earlier.score(args, policy=POLICY, ablations=ABLATIONS)
        return
    if args.stage == 'publish':
        cache = earlier.echo.stage.registered.coverage.RUNS[DATASET]
        control = earlier.RUNS[DATASET]
        earlier.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                             runs_by_dataset=RUNS, panel_history=EXCLUDED_PANELS,
                             additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt',
                                                 f'{control}/fit.json', f'{control}/model.pt'))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUNS[DATASET]:
        raise ValueError('Unexpected registered late prior run')
    if args.stage == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPU, minimum_free_mib=8192)
    elif args.stage == 'predict':
        controls = ((ABLATIONS['without_shared_prior'], without_shared_prior),
                    (ABLATIONS['source_budget'], partial(budget_control, project=rt['project'])))
        earlier.predict(rt, architecture=SharedLatePriorRecovery, fit_contract=expected, extra_controls=controls)
    else:
        fit(rt, smoke=args.stage == 'smoke')


if __name__ == '__main__':
    main()

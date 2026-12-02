"""Fit the registered WiSig echo-prior recipe with a disjoint, IQ-only source bank."""

import argparse
from copy import deepcopy
from functools import partial
from pathlib import Path

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_echo_identity_run as earlier
from experiments.pamf_lora_main import dura_real_gain_supervised_front_run as priority
from experiments.pamf_lora_main.dura_real_gain_expanded_source import checked_pair_extension
from experiments.pamf_lora_main.dura_real_gain_iq_supplement import SUPPLEMENT_BATCH, SUPPLEMENT_WEIGHT, paired_iq_loss
from experiments.pamf_lora_main.dura_real_gain_joint_action_prior_run import RUNS as EXTENSION_RUNS
from experiments.pamf_lora_main.dura_real_gain_unified_source_coverage import balanced_schedule


DATASET = earlier.DATASET
RUNS = {DATASET: '20261202-phase1-wisig-expanded-stage-priors-s2026121469-r01'}
EXTRA_SEED = 2026121469
GPU = 1
PANEL_RUN = priority.RUNS[DATASET]
BUDGET_CONTROL = earlier.RUNS[DATASET]
ABLATIONS = dict(earlier.ABLATIONS, source_budget='source_budget_')


def expected(dataset):
    source = earlier.expected(dataset)
    return dict(source, method='disjoint_iq_supplement_for_source_echo_priors',
                extra_IQ_pair_run=EXTENSION_RUNS[dataset], extra_source_U=source['source_U'],
                total_source_U=2 * source['source_U'], extra_source_seed=EXTRA_SEED,
                extra_source_batch=SUPPLEMENT_BATCH, extra_source_loss_weight=SUPPLEMENT_WEIGHT,
                extra_source_teacher_reads=0, extra_source_u_label_reads=0)


def panel(rt):
    prior = Path(rt['project']) / 'runs' / PANEL_RUN
    if read(prior / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('Expected the preceding fixed 14-7 panel')
    return read(prior / 'panel.json')


def extra_loss_factory(rt, ids, proof, *, smoke):
    _, extra = checked_pair_extension(rt, ids, EXTENSION_RUNS)
    per_session = proof['source_per_session']
    if smoke:
        extra = tuple(x[::per_session][:3] for x in extra)
        schedule = np.arange(len(extra[0]))[None, :]
    else:
        schedule = balanced_schedule(proof['source_sessions'], per_session, proof['steps'], SUPPLEMENT_BATCH,
                                     np.random.default_rng(EXTRA_SEED))
    device = earlier.base.DEVICE
    cache = tuple(x.to(device) for x in extra)
    rows = iter(torch.tensor(schedule.tolist(), device=device, dtype=torch.long))
    print('DISJOINT_IQ_ONLY_SOURCE_BANK', len(cache[0]), schedule.size, flush=True)

    def loss(model):
        batch = next(rows)
        return paired_iq_loss(model, *(wave.index_select(0, batch) for wave in cache))

    return loss


def fit(rt, *, smoke):
    source = earlier.source
    earlier.echo.previous.fit(rt, smoke=smoke, anchor=expected(DATASET)['source_anchor'],
                              architecture=earlier.EchoIdentityRecovery, fit_contract=expected,
                              smoke_check=earlier.check_initial, prior_learning_rate=source.base_run.PRIOR_LR,
                              training_endpoints=source.base_run.training_endpoints,
                              training_readout=source.objective.training_readout,
                              extra_groups=lambda model: ((model.echo_dose, earlier.ECHO_LR),),
                              batch_sizes=None if smoke else source.BATCH, extra_loss_factory=extra_loss_factory)


def budget_control(candidate, *, project):
    root = Path(project) / 'runs' / BUDGET_CONTROL
    proof = read(root / 'fit.json')
    checkpoint = torch.load(root / 'model.pt', map_location=earlier.base.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof or any(proof.get(k) != v for k, v in earlier.expected(DATASET).items()):
        raise ValueError('Expected the existing identical-budget supervised source reference')
    model = deepcopy(candidate)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model.eval().requires_grad_(False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='state', required=True)
    for state in ('dispatch', 'smoke', 'fit', 'predict'):
        actions.add_parser(state).add_argument('runtime', type=Path)
    publish = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = actions.add_parser('score')
    for name in ('screen', 'output', 'project'):
        truth.add_argument('--' + name, required=True, type=Path)
    args = parser.parse_args()
    if args.state == 'score':
        earlier.score(args, policy=priority.POLICY, ablations=ABLATIONS)
        return
    if args.state == 'publish':
        cache = earlier.echo.stage.registered.coverage.RUNS[DATASET]
        extension = EXTENSION_RUNS[DATASET]
        earlier.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET, runner=__spec__.name,
                             runs_by_dataset=RUNS, panel_history=(PANEL_RUN,),
                             additional_sources=(f'{cache}/fit.json', f'{cache}/legal-source-pairs.pt',
                                                 f'{extension}/expanded-source.json', f'{extension}/new-source-pairs.pt',
                                                 f'{BUDGET_CONTROL}/fit.json', f'{BUDGET_CONTROL}/model.pt'))
        return
    rt = read(args.runtime)
    if rt['dataset'] != DATASET or rt['run_id'] != RUNS[DATASET]:
        raise ValueError('Unexpected registered WiSig source supplement experiment')
    if args.state == 'dispatch':
        from experiments.pamf_lora_main.dura_real_gain_paired_run import run_stages

        run_stages(args.runtime, rt, __spec__.name, panel, gpu_index=GPU, minimum_free_mib=8192)
    elif args.state == 'predict':
        earlier.predict(rt, fit_contract=expected,
                        extra_controls=((ABLATIONS['source_budget'], partial(budget_control, project=rt['project'])),))
    else:
        fit(rt, smoke=args.state == 'smoke')


if __name__ == '__main__':
    main()

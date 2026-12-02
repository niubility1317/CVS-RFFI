"""Refit the action-power-normalized DURA fusion and run both formal seven-view tests."""

import argparse
from collections import Counter
import os
from pathlib import Path, PurePosixPath

import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read
from experiments.pamf_lora_main import dura_real_gain_relative_map_run as pilot
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_long as full
from experiments.pamf_lora_main.dura_real_gain_observation_increment import TRUST_BUFFERS
from experiments.pamf_lora_main.dura_real_gain_stage_trust import TrustedStageRecovery
from experiments.pamf_lora_main.publish import release, release_commit


RUN = '20261203-phase1-unified-relative-map-retest-s2026120501-r02'
MODULE = 'experiments.pamf_lora_main.dura_real_gain_relative_map_formal'
STEPS = 4800
FIT_SEEDS = {'lora': 2026120501, 'wisig': 2026120509}
GPUS = (7, 3)
BASE, core = full.BASE, pilot.core


def select_devices(inventory, contexts, own_devices):
    active = Counter(uuid for uuid, _ in set(contexts))
    candidates = [(int(gpu), int(free), active[uuid]) for gpu, uuid, free in inventory
                  if int(gpu) in GPUS and int(gpu) not in own_devices and int(free) >= full.MIN_FREE_MIB]
    return [gpu for gpu, _, _ in sorted(candidates, key=lambda card: (card[2], -card[1], GPUS.index(card[0])))]


def fit_contract(dataset, commit):
    proof = pilot.fit_identity(dataset)
    del proof['evaluation_seed']
    return dict(proof, run_id=RUN, seed=FIT_SEEDS[dataset], steps=STEPS, code_commit=commit)


def check_fit(root, dataset, commit):
    proof = read(Path(root) / 'fit.json')
    expected = dict(fit_contract(dataset, commit), status='FIT_FROZEN', selection='fixed final source step')
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the fixed final source-only relative MAP fit')
    return proof


def build_recovery(rt, inherited):
    proof, weights = full.formal.fit_state(rt)
    trusted = TrustedStageRecovery(inherited, proof['source_anchor']).to(BASE.DEVICE).eval()
    with torch.no_grad():
        for key in TRUST_BUFFERS:
            getattr(trusted, key).copy_(weights[key])
    return pilot.RelativeMapRecovery(trusted).to(BASE.DEVICE).eval()


def bind_frozen_recovery(rt, inherited):
    root = Path(rt['run_root'])
    check_fit(root, rt['dataset'], rt['code_commit'])
    model = build_recovery(rt, inherited)
    state = torch.load(root / 'priors.pt', map_location=BASE.DEVICE, weights_only=True)
    model.priors.load_state_dict(state, strict=True)
    return model.requires_grad_(False)


def worker(runtime, name, gpu):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered single physical GPU binding')
    dataset, shard = full.JOBS[name]
    rt = full.worker_runtime(runtime, dataset)
    if shard is not None:
        full.formal.predict(rt, shard, gpu=gpu, bind_recovery=bind_frozen_recovery, benchmark=True)
        return
    numerical_policy()
    budget = core.SourceBudget(FIT_SEEDS[dataset], STEPS, pilot.BATCH[dataset],
                               pilot.coverage.PER_SESSION[dataset], pilot.HOLDOUT, pilot.LR)
    torch.manual_seed(budget.seed)
    _, source, allowed, inherited, teacher = BASE.bind_source(rt)
    model = build_recovery(rt, inherited)
    _, names = pilot.parent.source_coverage.source_domains(rt, source)
    core.fit(rt, Path(rt['run_root']), model, model.source, teacher, allowed, budget=budget,
             source_objective=pilot.phase_objective, extra_loss=pilot.difficult_pair_loss,
             fit_contract=lambda side: fit_contract(side, rt['code_commit']), source_group_names=names,
             cache_on_cpu=dataset == 'lora', smoke_atol=3.e-6, smoke_check=pilot.source_smoke)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE

    ctx = read(context)
    rt = {key: ctx[key] for key in ('project', 'python', 'frozen_sources')}
    rt['verified_evaluation_contexts'] = ctx.get('verified_evaluation_contexts', {})
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    target = releases / '20261122-phase1-lora-full-aligned-data-r01-release' / 'data' / 'target'
    inputs = [releases / f'{BASE.FORMAL_PARENT}-release', target, runs / REFERENCE]
    for dataset in full.DATASETS:
        inputs.extend((runs / BASE.PARENT / dataset, runs / BASE.CACHE / dataset,
                       runs / pilot.coverage.RUNS[dataset], runs / full.short.RUNS[dataset]))
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo),
              release_root=str(releases / f'{RUN}-release'), run_root=str(runs / RUN),
              native_target_root=str(target), external_releases=list(map(str, inputs)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


def score_lora(args):
    full.qualified_scoring(args.root, run_id=RUN)
    panel = read(args.panel)
    if (panel['run_id'], panel['dataset'], panel['receiver'], panel['count']) != (
            pilot.RUN, 'lora', pilot.RX['lora'], pilot.COUNTS['lora']):
        raise ValueError('Expected the registered LoRa nomination panel')
    full.formal.score_lora(args.root / 'lora', args.control, args.historical, args.data, args.output,
                          exclude_panel=args.panel)


def score_wisig(args):
    full.qualified_scoring(args.project / 'runs' / RUN, run_id=RUN)
    full.formal.score_wisig(args.project, args.output, candidate_run=f'{RUN}/wisig',
                           exclude_panels=(f'{pilot.RUN}/wisig',), expected_excluded=pilot.COUNTS['wisig'])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    child = actions.add_parser('worker')
    child.add_argument('runtime', type=Path)
    child.add_argument('name', choices=tuple(full.JOBS))
    child.add_argument('gpu', type=int, choices=full.GPU_PRIORITY)
    for action, names in (('publish', ('repo', 'output', 'context', 'ssh-config')),
                          ('score-lora', ('root', 'control', 'historical', 'data', 'panel', 'output')),
                          ('score-wisig', ('project', 'output'))):
        command = actions.add_parser(action)
        for name in names:
            command.add_argument('--' + name, type=Path, required=True)
    args = parser.parse_args()
    if args.action == 'publish':
        publish(args.repo, args.output, args.context, args.ssh_config)
    elif args.action == 'score-lora':
        score_lora(args)
    elif args.action == 'score-wisig':
        score_wisig(args)
    else:
        runtime = read(args.runtime)
        if (runtime['run_id'], runtime['runner']) != (RUN, MODULE) or not runtime['code_commit']:
            raise ValueError('Unexpected formal relative MAP run identity')
        if args.action == 'dispatch':
            full.dispatch(runtime, args.runtime, check_fit=check_fit, select_devices=select_devices)
        else:
            worker(runtime, args.name, args.gpu)


if __name__ == '__main__':
    main()

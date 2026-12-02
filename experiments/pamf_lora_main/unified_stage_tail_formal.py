"""Refit the selected complete Practical cascade and score both formal matrices."""

import argparse
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path, PurePosixPath

import torch

from experiments.pamf_lora_main import unified_practical_merge_formal as workflow
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as source
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange


RUN = '20261202-phase1-unified-practical-stage-tail-formal-s2026122451-r01'
TRAIN_RUN = '20261202-phase1-unified-practical-stage-tail-train-s2026122451-r01'
SCORE_RUN = '20261202-phase1-unified-practical-stage-tail-score-s2026122451-r01'
MODULE = 'experiments.pamf_lora_main.unified_stage_tail_formal'
METHOD = 'stage_tail_cascade'
SOURCE_COMMIT = '1dcc24babd5fe9a9c1f0b2dd46c5805a32294e7a'
TRAIN_GPUS = {'lora': 7, 'wisig': 6}
PARTS = {
    **{f'lora-{i}': ('lora', gpu, tuple(workflow.engine.TARGET[i::4]))
       for i, gpu in enumerate((7, 3, 2, 0))},
    'wisig-0': ('wisig', 6, ('cross_rx_head',)),
    'wisig-1': ('wisig', 5, ('cross_rx_tail', 'cross_both_all')),
}
engine, prediction = workflow.engine, workflow.prediction
route, read = source.route, source.read


def spec(runtime):
    rt = read(runtime)
    project = Path(rt['project'])
    if rt['run_id'] != RUN or Path(rt['run_root']) != project/'runs'/RUN:
        raise ValueError('Expected the immutable selected stage-tail formal run')
    return rt, project


def selection(project):
    folder = project/'runs'/source.RUN
    state = read(folder/'state.json')
    if state['status'] != f'{source.STATUS}_SCORED' or state['truth_last'] is not True or state['target_reads'] != 0:
        raise ValueError('Expected verified source-only evidence for the selected cascade')
    for side in TRAIN_GPUS:
        source.fit_frozen(folder/side, side, SOURCE_COMMIT)
    return dict(method=METHOD, source_run=source.RUN, source_commit=SOURCE_COMMIT,
                source_threshold_passed=False, target_reads=0)


def worker_train(runtime, side):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != TRAIN_RUN or root != project/'runs'/TRAIN_RUN:
        raise ValueError('Expected the registered source-only training root')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(TRAIN_GPUS[side]):
        raise ValueError('Expected the registered stage-tail training GPU')
    source.numerical_policy()
    torch.manual_seed(source.SEED)
    data, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed = route.load_model(project, side, 'cuda')
    teacher = route.joint.source_teacher(rt, side)
    anchor = source.stage.matched.stage.load_anchor(project, side)
    source.fit(rt, side, data, ids, spawn, fixed, anchor, teacher)
    source.fit_frozen(root/side, side, rt['code_commit'])
    resumed = torch.load(root/side/'head.pt', map_location='cpu', weights_only=True)['weights']
    screened = torch.load(project/'runs'/source.RUN/side/'head.pt',
                          map_location='cpu', weights_only=True)['weights']
    largest = max(float((value-screened[key]).abs().max()) for key, value in resumed.items())
    source.write(root/side/'source-reproduction.json', dict(dataset=side, source_run=source.RUN,
                 source_commit=SOURCE_COMMIT, maximum_parameter_difference=largest, target_reads=0))
    print('FORMAL_STAGE_TAIL_SOURCE_FROZEN', side, flush=True)


class StageTailDeployment(PracticalDualExchange):
    """Use the exact same cascade inside the native CUDA graph."""

    def selected(self, raw):
        frame, valid = self.prepare(raw)
        staged, staged_valid = self.fusion.stage_branch.selected(raw)
        features = self.fusion.prepare_staged(*frame, staged)
        output = self.fusion.render(features)[1]
        return output, valid & staged_valid & output.isfinite().all()


def load_candidate(project, side, *, code):
    root = project/'runs'/TRAIN_RUN
    state = read(root/'state.json')
    if (state['status'] != 'SOURCE_FROZEN' or state['target_reads'] != 0 or state['code_commit'] != code
            or state['selection']['method'] != METHOD):
        raise ValueError('Both fresh source fits must freeze before any formal target input')
    folder = root/side
    source.fit_frozen(folder, side, code)
    head = torch.load(folder/'head.pt', weights_only=True, map_location='cpu')
    if head['proof'] != read(folder/'fit.json'):
        raise ValueError('The formal stage-tail checkpoint differs from its source proof')
    anchor = source.stage.matched.stage.load_anchor(project, side)
    fixed = route.load_model(project, side, prediction.DEVICE)
    cascade = source.load_components(project, side, fixed, anchor)
    torch.nn.ModuleList((cascade.gate, cascade.strength)).load_state_dict(head['weights'], strict=True)
    model = StageTailDeployment(fixed, anchor)
    model.fusion = cascade
    model.to(prediction.DEVICE).eval().requires_grad_(False)
    return workflow.FormalRestorer(model, side).eval()


def assemble(root, project):
    workflow.assemble_wisig(root, workflow.WISIG_RANGES)
    workflow.original_assemble(root, project)


@contextmanager
def bind(code=None):
    old = engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.PARTS, engine.load_candidate, engine.assemble
    old_train = engine.training.RUN, engine.training.METHOD
    engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.PARTS = RUN, SCORE_RUN, MODULE, PARTS
    engine.load_candidate, engine.assemble = partial(load_candidate, code=code), assemble
    engine.training.RUN, engine.training.METHOD = TRAIN_RUN, METHOD
    try:
        yield
    finally:
        engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.PARTS, engine.load_candidate, engine.assemble = old
        engine.training.RUN, engine.training.METHOD = old_train


def dispatch(runtime):
    rt, project = spec(runtime)
    proof = selection(project)
    root = project/'runs'/TRAIN_RUN
    training_plan = dict(rt, run_id=TRAIN_RUN, run_root=str(root))
    plan_path = Path(rt['release_root'])/'source-worker-runtime.json'
    source.write(plan_path, training_plan)
    route.joint.window_screen.run_workers(plan_path, run=TRAIN_RUN, module=MODULE, gpus=TRAIN_GPUS)
    for side in TRAIN_GPUS:
        source.fit_frozen(root/side, side, rt['code_commit'])
    route.joint.training.write_atomic(root/'state.json',
        dict(status='SOURCE_FROZEN', code_commit=rt['code_commit'], target_reads=0, selection=proof))
    with bind(rt['code_commit']):
        engine.dispatch(runtime)


def worker(runtime, part):
    rt, _ = spec(runtime)
    dataset, gpu, members = PARTS[part]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered formal cascade prediction GPU')
    source.numerical_policy()
    root = Path(rt['run_root'])
    profile = partial(engine.latency, root/f'{dataset}-latency.json') if part in engine.LATENCY_PARTS else None
    options = dict(part=(part, members), batch_size=engine.BATCH[dataset], profile=profile,
                   source_smoke=workflow.FormalRestorer.verify_source)
    with bind(rt['code_commit']), engine.prediction_identity():
        if dataset == 'lora':
            with engine.lora_renderer(rt) as render:
                prediction.worker(runtime, dataset, render_lora=render, **options)
        else:
            prediction.worker(runtime, dataset, wisig_parts=workflow.WISIG_RANGES, **options)


def score_wisig(runtime):
    rt, _ = spec(runtime)
    with bind(rt['code_commit']):
        engine.score_wisig(runtime)


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    with bind():
        engine.watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {name: ctx[name] for name in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    exposure = project/'local_artifacts'/'shared_exposed_complementarity_20261129'/'formal_exposure.json'
    dependencies = (runs/source.RUN, runs/source.lag.CACHE_RUN, runs/source.archive.merge.RUN,
                    runs/source.tail_source.RUN, runs/prediction.BASELINE, exposure,
                    releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target',
                    runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(runs/RUN),
              release_root=str(releases/(RUN+'-release')), exposure_file=str(exposure),
              cpu_workers=6, external_releases=list(map(str, dependencies)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score-wisig'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('part', choices=(*TRAIN_GPUS, *PARTS))
    pub = commands.add_parser('publish')
    for field in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    local = commands.add_parser('watch-local')
    for field in ('ssh-config','local-root','dataset','exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    args = vars(parser.parse_args())
    if args['action'] == 'worker' and args['part'] in TRAIN_GPUS:
        args['action'] = 'training-worker'
        args['side'] = args.pop('part')
    actions = {'dispatch': dispatch, 'worker': worker, 'training-worker': worker_train,
               'score-wisig': score_wisig, 'publish': publish, 'watch-local': watch_local}
    actions[args.pop('action')](**args)

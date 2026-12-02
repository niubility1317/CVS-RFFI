"""Refit the chosen direct refinement-tail arm and run its formal Practical matrix."""

import argparse
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path, PurePosixPath

import torch
from torch import nn

from experiments.pamf_lora_main import unified_practical_merge_formal as workflow
from experiments.pamf_lora_main import unified_refinement_tail_source as source
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_stage_tail_cascade import terminal_gain
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-refinement-tail-formal-s2026122491-r01'
TRAIN_RUN = '20261202-phase1-unified-practical-refinement-tail-train-s2026122491-r01'
SCORE_RUN = '20261202-phase1-unified-practical-refinement-tail-score-s2026122491-r01'
MODULE = 'experiments.pamf_lora_main.unified_refinement_tail_formal'
METHOD = 'refinement_full_tail'
SOURCE_COMMIT = 'f8bd3426d289ddf9374e1e1d33b6674e2d258dca'
TRAIN_GPUS = {'lora': 5, 'wisig': 1}
PARTS = {
    **{f'lora-{i}': ('lora', gpu, tuple(workflow.engine.TARGET[i::3]))
       for i, gpu in enumerate((7, 2, 1))},
    'wisig-0': ('wisig', 5, ('cross_rx_head',)),
    'wisig-1': ('wisig', 6, ('cross_rx_tail', 'cross_both_all')),
}
engine, prediction = workflow.engine, workflow.prediction
cascade, read = source.cascade, source.read
tail = cascade.tail_source


def spec(runtime):
    rt = read(runtime)
    project = Path(rt['project'])
    if rt['run_id'] != RUN or Path(rt['run_root']) != project/'runs'/RUN:
        raise ValueError('Expected the registered direct refinement-tail formal run')
    return rt, project


def selection(project):
    root = project/'runs'/source.RUN
    proof = read(root/'state.json')
    if (proof['status'] != f'{source.STATUS}_SCORED' or proof['truth_last'] is not True
            or proof['target_reads'] != 0 or proof['passes'][METHOD] != {'lora': True, 'wisig': False}):
        raise ValueError('Expected the scored source-only direct arm')
    for side in TRAIN_GPUS:
        if read(root/side/'fit.json') != source.fixed_contract(SOURCE_COMMIT, side):
            raise ValueError('The registered source-only architecture or checkpoint changed')
    return dict(method=METHOD, source_run=source.RUN, source_commit=SOURCE_COMMIT,
                source_passes=proof['passes'][METHOD], target_reads=0)


class DirectRefinementTail(nn.Module):
    """Deploy the direct source arm in both registered native layouts."""

    def __init__(self, screened):
        super().__init__()
        self.screened = screened

    def selected(self, raw):
        frame, valid = self.screened.prepare(raw)
        fusion = self.screened.fusion
        refined, refined_valid = fusion.refinement.selected(raw)
        terminal = fusion.terminal_wave(*frame)
        wave = refined * (1. + terminal_gain(frame.reference, terminal))
        return wave, valid & refined_valid & wave.isfinite().all()

    def forward(self, native):
        validate_native_iq(native)
        paired = native.ndim == 3
        wave, valid = self.selected(complex_iq(native) if paired else native)
        if not bool(valid):
            raise FloatingPointError('Invalid direct refinement-tail waveform')
        return pair(wave) if paired else wave


def components(project, side):
    fixed = source.route.load_model(project, side, 'cuda')
    anchor = source.stage.matched.stage.load_anchor(project, side)
    return fixed, anchor


def worker_train(runtime, side):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != TRAIN_RUN or root != project/'runs'/TRAIN_RUN:
        raise ValueError('Expected the registered source-only refit root')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(TRAIN_GPUS[side]):
        raise ValueError('Expected the registered source-only refit GPU')
    source.base.numerical_policy()
    torch.manual_seed(tail.SEED)
    data, ids, spawn = source.route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed, anchor = components(project, side)
    teacher = source.route.joint.source_teacher(rt, side)
    trained = tail.fit(rt, side, data, ids, spawn, fixed, anchor, teacher)
    tail.fit_frozen(root/side, side, rt['code_commit'])
    screened = source.make_model(project, side, fixed, anchor)
    largest = max(float((value-trained.state_dict()[key]).abs().max())
                  for key, value in screened.fusion.tail.state_dict().items())
    model = DirectRefinementTail(screened)
    reference_fit_ids, _ = source.stage.cache.previous.fit_and_used(ids)
    manifest = source.lag.cache_contract(side, reference_fit_ids, rt['frozen_sources'])
    inputs, _, _ = source.lag.load_cache(project/'runs'/source.lag.CACHE_RUN/side/'source-u-contexts.pt',
                                         manifest, 'cpu')
    raw = inputs[0].received[:source.stage.BATCH[side]].cuda()
    with torch.no_grad():
        frame, valid = screened.prepare(raw)
        expected, _, _, screened_valid = screened.fusion.readouts(*frame)
        torch.testing.assert_close(model.selected(raw)[0], expected, rtol=0., atol=0.)
        screened.fusion.tail = trained
        actual, actual_valid = model.selected(raw)
        if not bool(valid & screened_valid & actual_valid):
            raise FloatingPointError('The source-only direct-arm refit smoke produced invalid IQ')
        torch.testing.assert_close(actual, expected, rtol=1.e-5, atol=1.e-6)
        torch.testing.assert_close(teacher(actual).argmax(1), teacher(expected).argmax(1), rtol=0., atol=0.)
    source.base.write(root/side/'source-reproduction.json',
                      dict(dataset=side, original_tail_commit=cascade.TAIL_COMMIT,
                           maximum_parameter_difference=largest, direct_iq_and_predictions_match=True,
                           target_reads=0))
    print('FORMAL_DIRECT_REFINEMENT_TAIL_SOURCE_FROZEN', side, flush=True)


def load_candidate(project, side, *, code):
    root = project/'runs'/TRAIN_RUN
    state = read(root/'state.json')
    if (state['status'] != 'SOURCE_FROZEN' or state['code_commit'] != code or state['target_reads'] != 0
            or state['selection']['method'] != METHOD):
        raise ValueError('Both source refits must freeze before formal target inference')
    folder = root/side
    tail.fit_frozen(folder, side, code)
    payload = torch.load(folder/'head.pt', weights_only=True, map_location='cpu')
    if payload['proof'] != read(folder/'fit.json'):
        raise ValueError('The refitted terminal head differs from its source-only proof')
    fixed, anchor = components(project, side)
    screened = source.make_model(project, side, fixed, anchor)
    screened.fusion.tail.load_state_dict(payload['weights'], strict=True)
    return workflow.FormalRestorer(DirectRefinementTail(screened).eval(), side).eval()


@contextmanager
def bind(code=None):
    old = engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.PARTS, engine.load_candidate, engine.assemble
    old_train = engine.training.RUN, engine.training.METHOD
    engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.PARTS = RUN, SCORE_RUN, MODULE, PARTS
    engine.load_candidate, engine.assemble = partial(load_candidate, code=code), workflow.assemble
    engine.training.RUN, engine.training.METHOD = TRAIN_RUN, METHOD
    try:
        yield
    finally:
        engine.RUN, engine.SCORE_RUN, engine.MODULE, engine.PARTS, engine.load_candidate, engine.assemble = old
        engine.training.RUN, engine.training.METHOD = old_train


def dispatch(runtime):
    rt, project = spec(runtime)
    selected = selection(project)
    root = project/'runs'/TRAIN_RUN
    plan = Path(rt['release_root'])/'source-worker-runtime.json'
    source.base.write(plan, dict(rt, run_id=TRAIN_RUN, run_root=str(root)))
    source.route.joint.window_screen.run_workers(plan, run=TRAIN_RUN, module=MODULE, gpus=TRAIN_GPUS)
    for side in TRAIN_GPUS:
        tail.fit_frozen(root/side, side, rt['code_commit'])
    source.route.joint.training.write_atomic(root/'state.json',
        dict(status='SOURCE_FROZEN', code_commit=rt['code_commit'], target_reads=0, selection=selected))
    with bind(rt['code_commit']):
        engine.dispatch(runtime)


def worker(runtime, part):
    rt, _ = spec(runtime)
    side, gpu, members = PARTS[part]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered direct refinement-tail prediction GPU')
    source.base.numerical_policy()
    root = Path(rt['run_root'])
    profile = partial(engine.latency, root/f'{side}-latency.json') if part in engine.LATENCY_PARTS else None
    options = dict(part=(part, members), batch_size=engine.BATCH[side], profile=profile,
                   source_smoke=workflow.FormalRestorer.verify_source)
    with bind(rt['code_commit']), engine.prediction_identity():
        if side == 'lora':
            with engine.lora_renderer(rt) as render:
                prediction.worker(runtime, side, render_lora=render, **options)
        else:
            prediction.worker(runtime, side, wisig_parts=workflow.WISIG_RANGES, **options)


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
    dependencies = (runs/source.RUN, runs/source.graft.RUN, runs/cascade.archive.merge.RUN,
                    runs/tail.RUN, runs/tail.previous.RUN, runs/source.lag.CACHE_RUN,
                    runs/prediction.BASELINE, exposure,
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
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    local = commands.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--'+field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    args = vars(parser.parse_args())
    if args['action'] == 'worker' and args['part'] in TRAIN_GPUS:
        args['action'] = 'training-worker'
        args['side'] = args.pop('part')
    actions = {'dispatch': dispatch, 'worker': worker, 'training-worker': worker_train,
               'score-wisig': score_wisig, 'publish': publish, 'watch-local': watch_local}
    actions[args.pop('action')](**args)

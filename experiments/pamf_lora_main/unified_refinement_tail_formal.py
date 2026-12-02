"""Refit the chosen direct refinement-tail arm and run its formal Practical matrix."""

import argparse
from contextlib import contextmanager
from copy import deepcopy
from functools import partial
import os
from pathlib import Path, PurePosixPath
import time

import torch
from torch import nn

from experiments.pamf_lora_main import unified_practical_merge_formal as workflow
from experiments.pamf_lora_main import unified_refinement_tail_source as source
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_stage_tail_cascade import terminal_gain
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261203-phase1-unified-practical-refinement-tail-retest-s2026120521-r01'
TRAIN_RUN = '20261203-phase1-unified-practical-refinement-tail-train-s2026120521-r01'
SCORE_RUN = '20261203-phase1-unified-practical-refinement-tail-score-s2026120521-r01'
MODULE = 'experiments.pamf_lora_main.unified_refinement_tail_formal'
METHOD = 'refinement_full_tail'
SOURCE_COMMIT = 'f8bd3426d289ddf9374e1e1d33b6674e2d258dca'
TRAIN_GPUS = {'lora': 2, 'wisig': 0}
SEEDS = {'lora': 2026120521, 'wisig': 2026120529}
PARTS = {
    **{f'lora-{i}': ('lora', gpu, tuple(workflow.engine.TARGET[i::3]))
       for i, gpu in enumerate((2, 0, 2))},
    'wisig-0': ('wisig', 0, ('cross_rx_head',)),
    'wisig-1': ('wisig', 2, ('cross_rx_tail', 'cross_both_all')),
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


def configure_fit(side):
    workflow.RUN, workflow.TRAIN_RUN, workflow.TRAIN_GPUS = RUN, f'{TRAIN_RUN}/refinement', TRAIN_GPUS
    workflow.stage.SEED = SEEDS[side]
    tail.SEED = SEEDS[side] + 1


def fresh_model(root, side, code, fixed, anchor, *, trained_tail=None):
    configure_fit(side)
    fit_root = root/'refinement'
    stage_proof = workflow.fit_proof(fit_root, side, code)
    payload = torch.load(fit_root/side/'model.pt', map_location='cpu', weights_only=True)
    if payload['proof'] != stage_proof or stage_proof['anchor'] != anchor:
        raise ValueError('Expected the fresh source-only refinement fit')
    refine = workflow.PracticalStageTunedRecovery(deepcopy(fixed), anchor).eval()
    coarse, _ = refine.stage_layers()
    merged = workflow.PracticalStageTunedRecovery(deepcopy(fixed), anchor).eval()
    merged.load_state_dict(payload['model'], strict=True)
    _, refinement = source.graft.separate_weights(refine.trainable_stages().state_dict(),
                                                   merged.trainable_stages().state_dict(), len(coarse))
    refine.trainable_stages().load_state_dict(refinement, strict=True)
    tail.fit_frozen(root/side, side, code)
    if trained_tail is None:
        terminal = torch.load(root/side/'head.pt', map_location='cpu', weights_only=True)
        if terminal['proof'] != read(root/side/'fit.json'):
            raise ValueError('The refitted terminal head differs from its source-only proof')
        trained_tail = cascade.LocalDetailFusion().cuda()
        trained_tail.load_state_dict(terminal['weights'], strict=True)
    screened = source.PracticalDualExchange(fixed, anchor)
    screened.fusion = source.RefinementTail(refine, trained_tail)
    return DirectRefinementTail(screened.cuda().eval().requires_grad_(False)).eval()


def worker_train(runtime, side):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != TRAIN_RUN or root != project/'runs'/TRAIN_RUN:
        raise ValueError('Expected the registered source-only refit root')
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(TRAIN_GPUS[side]):
        raise ValueError('Expected the registered source-only refit GPU')
    start = time.monotonic()
    torch.cuda.reset_peak_memory_stats()
    configure_fit(side)
    for arm in (*workflow.ARMS, ''):
        (root/'refinement'/arm/side).mkdir(parents=True, exist_ok=False)
    workflow.worker_train(Path(rt['release_root'])/'runtime.json', side)
    source.base.numerical_policy()
    torch.manual_seed(tail.SEED)
    data, ids, spawn = source.route.joint.window_screen.source_with_spawn_path(rt, side)
    fixed, anchor = components(project, side)
    teacher = source.route.joint.source_teacher(rt, side)
    trained = tail.fit(rt, side, data, ids, spawn, fixed, anchor, teacher)
    model = fresh_model(root, side, rt['code_commit'], fixed, anchor, trained_tail=trained)
    reference_fit_ids, _ = source.stage.cache.previous.fit_and_used(ids)
    manifest = source.lag.cache_contract(side, reference_fit_ids, rt['frozen_sources'])
    inputs, _, _ = source.lag.load_cache(project/'runs'/source.lag.CACHE_RUN/side/'source-u-contexts.pt',
                                         manifest, 'cpu')
    raw = inputs[0].received[:source.stage.BATCH[side]].cuda()
    with torch.no_grad():
        screened = model.screened
        frame, valid = screened.prepare(raw)
        expected, _, _, screened_valid = screened.fusion.readouts(*frame)
        native = raw if side == 'lora' else pair(raw)
        actual = model(native)
        if not bool(valid & screened_valid) or actual.shape != native.shape or actual.dtype != native.dtype:
            raise FloatingPointError('The source-only direct-arm refit smoke produced invalid IQ')
        torch.testing.assert_close(actual if side == 'lora' else complex_iq(actual), expected, rtol=0., atol=0.)
    source.base.write(root/side/'source-native-proof.json',
                      dict(dataset=side, stage_seed=SEEDS[side], tail_seed=tail.SEED,
                           parameters=sum(p.numel() for p in model.parameters()), native_smoke=True,
                           training_elapsed_seconds=time.monotonic()-start,
                           peak_cuda_allocated_bytes=torch.cuda.max_memory_allocated(),
                           peak_cuda_reserved_bytes=torch.cuda.max_memory_reserved(),
                           target_reads=0, recovered_from='fresh phase1 source fits'))
    print('FORMAL_DIRECT_REFINEMENT_TAIL_SOURCE_FROZEN', side, flush=True)


def load_candidate(project, side, *, code):
    root = project/'runs'/TRAIN_RUN
    state = read(root/'state.json')
    if (state['status'] != 'SOURCE_FROZEN' or state['code_commit'] != code or state['target_reads'] != 0
            or state['selection']['method'] != METHOD):
        raise ValueError('Both source refits must freeze before formal target inference')
    fixed, anchor = components(project, side)
    return workflow.FormalRestorer(fresh_model(root, side, code, fixed, anchor), side).eval()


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
        configure_fit(side)
        workflow.fit_proof(root/'refinement', side, rt['code_commit'])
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
    dependencies = (runs/source.RUN, runs/source.route.parent.RUN,
                    runs/tail.previous.RUN, runs/source.lag.CACHE_RUN,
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

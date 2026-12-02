"""Refit the selected Practical half merge and run the matched formal seven-view test."""

import argparse
from contextlib import contextmanager
from functools import partial
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
import time

import numpy as np
import torch
from torch import nn

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_best_formal as engine
from experiments.pamf_lora_main import unified_parameter_merge_source as parent
from experiments.pamf_lora_main import unified_practical_merge_replication as replication
from experiments.pamf_lora_main import unified_practical_stage_attribution as attribution
from experiments.pamf_lora_main.unified_inherited_fusion import UnifiedInheritedFusion
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_stage_tuning import PracticalStageTunedRecovery, repair_and_group_keep
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-half-merge-formal-s2026122071-r01'
TRAIN_RUN = '20261202-phase1-unified-practical-half-merge-train-s2026122071-r01'
SCORE_RUN = '20261202-phase1-unified-practical-half-merge-score-s2026122071-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_merge_formal'
METHOD = 'practical_half_strength_merge'
STRENGTH = .5
ARMS = {'group': False, 'low_panel': True}
TRAIN_GPUS = {'lora': 1, 'wisig': 5}
WISIG_RANGES = {'cross_rx_head': ('cross_rx', 0, 84000),
                'cross_rx_tail': ('cross_rx', 84000, 126000),
                'cross_both_all': ('cross_both', 0, 42000)}
PARTS = {
    **{f'lora-{i}': ('lora', gpu, tuple(engine.TARGET[i::4])) for i, gpu in enumerate((1, 7, 2, 0))},
    'wisig-0': ('wisig', 5, ('cross_rx_head',)),
    'wisig-1': ('wisig', 6, ('cross_rx_tail', 'cross_both_all')),
}
stage, read, write, route = parent.stage, parent.read, parent.write, parent.route
prediction = engine.prediction
original_assemble = engine.assemble


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered Practical half-merge formal run')
    return rt, project, project / 'runs' / TRAIN_RUN


def source_selection(project):
    checks = ((replication.RUN, f'{replication.STATUS}_SCORED'),
              (attribution.RUN, f'{attribution.STATUS}_SCORED'))
    for run, status in checks:
        proof = read(project / 'runs' / run / 'state.json')
        if proof['status'] != status or proof['truth_last'] is not True or proof['target_reads'] != 0:
            raise ValueError('Formal recipe requires the registered source-only comparisons')
    return dict(method=METHOD, strength=STRENGTH, source_comparisons=[run for run, _ in checks],
                target_reads=0, source_threshold_passed=False)


def expected_fit(dataset, code):
    return dict(status='SOURCE_FROZEN', run_id=TRAIN_RUN, code_commit=code, dataset=dataset, method=METHOD,
                strength=STRENGTH, mix=.5, steps_each=stage.STEPS, arms=list(ARMS), seed=stage.SEED,
                fit_source_u=stage.cache.FIT_COUNT, teacher_frozen=True, source_tx_reads=0,
                source_v_reads=0, target_reads=0, initialization=route.parent.RUN)


def worker_train(runtime, dataset):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(TRAIN_GPUS[dataset]):
        raise ValueError('Expected the registered physical training GPU')
    numerical_policy()
    torch.manual_seed(stage.SEED)
    source, ids, spawn = route.joint.window_screen.source_with_spawn_path(rt, dataset)
    teacher = route.joint.source_teacher(rt, dataset)
    fixed = route.load_model(project, dataset, torch.device('cuda'))
    anchor = stage.matched.stage.load_anchor(project, dataset)
    common = stage.prepare_fit(rt, dataset, source, ids, spawn, fixed, anchor, teacher)
    weights, arm_proofs = [], {}
    for name, guarded in ARMS.items():
        print('PRACTICAL_HALF_MERGE_TRAIN_ARM', dataset, name, flush=True)
        arm_root = root / name
        model = stage.fit(dict(rt, run_root=str(arm_root)), dataset, source, ids, spawn, fixed, anchor, teacher,
                          arms=('projected',), objective=repair_and_group_keep, use_guard=guarded,
                          status='FORMAL_PRACTICAL_' + name.upper(), prepared=common)['projected']
        weights.append(model.trainable_stages().state_dict())
        arm_proofs[name] = read(arm_root / dataset / 'fit.json')
    merged = PracticalStageTunedRecovery(fixed, anchor).eval()
    selected = merged.trainable_stages()
    selected.load_state_dict(parent.merge(selected.state_dict(), *weights, STRENGTH), strict=True)
    merged.requires_grad_(False)
    raw = common.first[:stage.FIT_BATCH[dataset]]
    native = raw if dataset == 'lora' else pair(raw)
    with torch.no_grad():
        deployed = merged(native)
        reference, valid = merged.selected(raw)
        if not bool(valid) or deployed.shape != native.shape or deployed.dtype != native.dtype:
            raise ValueError('The formal merge changed the registered native I/Q contract')
        torch.testing.assert_close(deployed if dataset == 'lora' else complex_iq(deployed), reference, rtol=0, atol=0)
    proof = dict(expected_fit(dataset, rt['code_commit']), reference=route.CONTROLS[dataset], anchor=anchor,
                 trainable_parameters=sum(x.numel() for x in selected.parameters()), source_training=arm_proofs)
    folder = root / dataset
    with (folder / 'model.pt').open('xb') as stream:
        torch.save(dict(proof=proof, model=merged.state_dict()), stream)
    route.joint.training.write_atomic(folder / 'fit.json', proof)
    print('PRACTICAL_HALF_MERGE_SOURCE_FROZEN', dataset, flush=True)


def fit_proof(root, dataset, code):
    proof = read(root / dataset / 'fit.json')
    if any(proof.get(key) != value for key, value in expected_fit(dataset, code).items()):
        raise ValueError('Expected the fresh formally frozen half merge')
    anchor = proof.get('anchor')
    if anchor not in (1, 2) or proof.get('reference') != route.CONTROLS[dataset]:
        raise ValueError('The trained native reference changed')
    for name, guarded in ARMS.items():
        arm = proof['source_training'][name]
        if (arm['steps'] != stage.STEPS or arm['fit_packets'] != stage.cache.FIT_COUNT
                or arm['source_role'] != 'U_s' or arm['source_tx_reads'] or arm['source_v_reads'] or arm['target_reads']
                or ('guard_groups' in arm) != guarded):
            raise ValueError('Incomplete lawful source training arm')
    return proof


def train(runtime, rt, project, root):
    selection = source_selection(project)
    if not set(TRAIN_GPUS.values()) <= route.joint.training.eligible_gpus():
        raise ValueError('Registered training GPUs have insufficient free memory')
    root.mkdir(exist_ok=False)
    for name in ARMS:
        for side in TRAIN_GPUS:
            (root / name / side).mkdir(parents=True)
    for side in TRAIN_GPUS:
        (root / side).mkdir()
    atomic = route.joint.training.write_atomic
    code, jobs = rt['code_commit'], {}
    try:
        for side, gpu in TRAIN_GPUS.items():
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2',
                       OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            with (root / side / 'worker.log').open('x', encoding='utf-8') as log:
                command = [sys.executable, '-u', '-m', MODULE, 'worker-train', str(runtime), side]
                jobs[side] = subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        atomic(root / 'state.json', dict(status='RUNNING', selection=selection, code_commit=code,
                    workers={side: job.pid for side, job in jobs.items()}, target_reads=0))
        exits = {side: job.wait() for side, job in jobs.items()}
        if any(exits.values()):
            raise RuntimeError(f'Formal Practical source workers failed: {exits}')
        for side in TRAIN_GPUS:
            fit_proof(root, side, code)
        atomic(root / 'state.json', dict(status='SOURCE_FROZEN', selection=selection, code_commit=code, target_reads=0))
    except Exception as error:
        atomic(root / 'state.json', dict(status='FAILED', error=str(error), target_reads=0))
        raise


class FormalRestorer(nn.Module):
    """Execute the constant source-selected output of the shared native graph."""

    def __init__(self, model, dataset):
        super().__init__()
        self.model = model
        self.paired = dataset == 'wisig'
        self.call = GraphCache(self.selected, validator=validate_native_iq)

    def native(self, raw):
        return pair(raw) if self.paired else raw

    def selected(self, native):
        return self.model.selected(complex_iq(native) if self.paired else native)

    def forward(self, raw):
        native = self.native(raw)
        wave, valid = self.call(native)
        if not bool(valid):
            raise FloatingPointError('Invalid frozen native restoration')
        return wave

    @torch.no_grad()
    def verify_source(self, raw):
        native = self.native(raw)
        deployed = self.model(native)
        if native.shape != deployed.shape or native.dtype != deployed.dtype:
            raise ValueError('The deployed I/Q layout differs from its native reference')
        expected = complex_iq(deployed) if self.paired else deployed
        torch.testing.assert_close(self(raw), expected, rtol=0, atol=0)


def load_candidate(project, dataset, *, code):
    folder = project / 'runs' / TRAIN_RUN
    state = read(folder / 'state.json')
    if state['status'] != 'SOURCE_FROZEN' or state['code_commit'] != code or state['target_reads']:
        raise ValueError('Both training runs must freeze before formal inference')
    proof = fit_proof(folder, dataset, code)
    payload = torch.load(folder / dataset / 'model.pt', weights_only=True, map_location='cpu')
    if payload['proof'] != proof:
        raise ValueError('The formal weights and fit proof differ')
    backbone = UnifiedInheritedFusion()
    model = PracticalStageTunedRecovery(backbone, proof['anchor'])
    model.load_state_dict(payload['model'], strict=True)
    return FormalRestorer(model.to(prediction.DEVICE).eval().requires_grad_(False), dataset).eval()


def split_members(split, count, ranges=WISIG_RANGES):
    entries = sorted((begin, end, name) for name, (part, begin, end) in ranges.items() if split == part)
    boundary, names = 0, []
    for begin, end, name in entries:
        if begin != boundary or not begin < end <= count:
            raise ValueError('WiSig split shards must cover consecutive physical rows')
        boundary = end
        names.append((name, end - begin))
    if boundary != count:
        raise ValueError('WiSig shard matrix is incomplete')
    return names


def assemble_wisig(root, ranges):
    folder = root / 'candidate' / 'wisig'
    for split, count in prediction.formal.SPLITS.items():
        members = split_members(split, count, ranges)
        destination = folder / split
        destination.mkdir()
        for key in ('ids', *prediction.formal.VIEWS):
            arrays = [np.load(folder / name / f'{key}.npy', allow_pickle=False) for name, _ in members]
            if any(values.shape != (size,) for values, (_, size) in zip(arrays, members, strict=True)):
                raise ValueError('A WiSig shard has the wrong physical row count')
            prediction.formal.save_array(destination / f'{key}.npy', np.concatenate(arrays))


def assemble(root, project):
    assemble_wisig(root, WISIG_RANGES)
    original_assemble(root, project)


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


def worker(runtime, part):
    rt, _, _ = spec(runtime)
    dataset, gpu, members = PARTS[part]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(gpu):
        raise ValueError('Expected the registered formal prediction GPU')
    numerical_policy()
    root = Path(rt['run_root'])
    profile = partial(engine.latency, root / f'{dataset}-latency.json') if part in engine.LATENCY_PARTS else None
    kwargs = dict(part=(part, members), batch_size=engine.BATCH[dataset], profile=profile,
                  source_smoke=FormalRestorer.verify_source)
    with bind(rt['code_commit']), engine.prediction_identity():
        if dataset == 'lora':
            with engine.lora_renderer(rt) as render:
                prediction.worker(runtime, dataset, render_lora=render, **kwargs)
        else:
            prediction.worker(runtime, dataset, wisig_parts=WISIG_RANGES, **kwargs)


def dispatch(runtime):
    rt, project, train_root = spec(runtime)
    train(runtime, rt, project, train_root)
    with bind(rt['code_commit']):
        engine.dispatch(runtime)


def score_wisig(runtime):
    rt, _, _ = spec(runtime)
    with bind(rt['code_commit']):
        engine.score_wisig(runtime)


def watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file):
    with bind():
        engine.watch_local(ssh_config, prediction_remote, local_root, dataset, exposure_file)


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    ctx = read(context)
    rt = {k: ctx[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project / 'runs', project / 'releases'
    exposure = project / 'local_artifacts' / 'shared_exposed_complementarity_20261129' / 'formal_exposure.json'
    dependencies = (runs / replication.RUN, runs / attribution.RUN, runs / prediction.BASELINE,
                    releases / '20261122-phase1-lora-full-aligned-data-r01-release' / 'data' / 'target',
                    runs / '20261123-phase1-wisig-r69-paired-main-m6-r01', exposure)
    rt.update(run_id=RUN, runner=MODULE, code_commit=release_commit(repo), run_root=str(runs / RUN),
              release_root=str(releases / (RUN + '-release')), exposure_file=str(exposure),
              cpu_workers=6, external_releases=list(map(str, dependencies)))
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker-train', 'worker', 'score-wisig'):
        child = actions.add_parser(name)
        child.add_argument('runtime', type=Path)
        if name == 'worker-train':
            child.add_argument('dataset', choices=tuple(TRAIN_GPUS))
        if name == 'worker':
            child.add_argument('part', choices=tuple(PARTS))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--' + field, type=Path, required=True)
    local = actions.add_parser('watch-local')
    for field in ('ssh-config', 'local-root', 'dataset', 'exposure-file'):
        local.add_argument('--' + field, type=Path, required=True)
    local.add_argument('--prediction-remote', required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker-train': worker_train, 'worker': worker,
     'score-wisig': score_wisig, 'publish': publish, 'watch-local': watch_local}[action](**args)

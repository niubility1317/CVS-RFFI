"""Replicate one frozen Practical candidate on the remaining source V packets."""

import argparse
import copy
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_parameter_merge_source as merge
from experiments.pamf_lora_main import unified_spectral_guard_confirm as panel
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq


RUN = '20261202-phase1-unified-practical-merge-replication-source-s2026122081-r01'
MODULE = 'experiments.pamf_lora_main.unified_practical_merge_replication'
STATUS = 'SOURCE_PRACTICAL_MERGE_REPLICATION'
MERGE_COMMIT = '89e3dd9ea032ac41cf27c0244495ed2d7447a9dd'
MODES = ('full', 'half_strength_merge')
GPUS = {'lora-0': 1, 'lora-1': 7, 'wisig-0': 5}
SHARDS = {'lora': ('lora-0', 'lora-1'), 'wisig': ('wisig-0',)}
SIM_WORKERS = {'lora': 5, 'wisig': 6}
SEED, DRAWS = 2026122081, 2000
VIEWS, BATCH = merge.VIEWS, merge.stage.BATCH
read, write, route = merge.read, merge.write, merge.route
validation, views = panel.validation, panel.observations


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable Practical merge replication run')
    return rt, project, root


def prior_and_panel(project, side):
    old = merge.frozen(project / 'runs' / merge.RUN, side, MERGE_COMMIT)
    return old, panel.source_panel(project, side, old)


def partition(rows, side):
    return dict(zip(SHARDS[side], np.array_split(rows, len(SHARDS[side])), strict=True))


def models(project, side):
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = merge.matched.stage.load_anchor(project, side)
    reference = merge.PracticalStageTunedRecovery(fixed, anchor).eval()
    candidate = merge.PracticalStageTunedRecovery(copy.deepcopy(fixed), anchor).eval()
    folder = project / 'runs' / merge.RUN / side
    proof = read(folder / 'fit.json')
    payload = torch.load(folder / 'heads.pt', weights_only=True, map_location='cpu')
    if payload['proof'] != proof or set(payload['weights']) != set(merge.STRENGTHS):
        raise ValueError('Expected the previously frozen merge weights')
    candidate.trainable_stages().load_state_dict(payload['weights'][MODES[1]], strict=True)
    return reference.requires_grad_(False), candidate.requires_grad_(False)


def paired_outputs(native, arms):
    raw = complex_iq(native) if native.ndim == 3 else native
    (a, valid_a), (b, valid_b) = (model.selected(raw) for model in arms)
    return a, b, valid_a & valid_b


def classify(teacher, waves, size, classes):
    logits = teacher(torch.cat(waves))
    if logits.shape != (len(MODES) * size, classes) or not bool(logits.isfinite().all()):
        raise ValueError('Invalid frozen source recognition outputs')
    return np.asarray(logits.argmax(1).reshape(len(MODES), size).cpu().tolist(), dtype=np.int16)


@torch.no_grad()
def smoke(project, side, old, metadata, arms, graph, teacher):
    saved = merge.matched.provenance.source_observations(project, side, old)
    iq, ids, rx, days = metadata
    row = int(validation.aligned_rows(old[0][:1], ids)[0])
    for view in VIEWS:
        replay = views.render(side, iq[row], row, ids[row], rx[row], days[row], view)
        if not np.array_equal(replay, validation.load_array(saved, view)[0]):
            raise ValueError(f'{side} {view} does not replay the registered observation')
    native = panel.prior.native_tensor(validation.load_array(saved, VIEWS[-1])[:BATCH[side]]).cuda()
    *waves, valid = graph(native)
    if not bool(valid):
        raise FloatingPointError('Frozen recovery failed the real-checkpoint smoke')
    for model, wave in zip(arms, waves, strict=True):
        deployed = model(native)
        if deployed.shape != native.shape or deployed.dtype != native.dtype:
            raise ValueError('The deployed model changed its native IQ contract')
        torch.testing.assert_close(complex_iq(deployed) if deployed.ndim == 3 else deployed, wave, rtol=0, atol=0)
    actual = classify(teacher, waves, len(native), validation.CLASSES_PER_SIDE[side])
    expected = old[3][-1, [merge.MODES.index(mode) for mode in MODES], :len(native)]
    if not np.array_equal(actual, expected):
        raise ValueError('Real-checkpoint decisions differ from the frozen pair')


@torch.no_grad()
def predict_chunk(values, side, graph, teacher):
    native = panel.prior.native_tensor(values).cuda()
    width = BATCH[side]
    decisions = []
    for batch in native.split(width):
        size = len(batch)
        if size != width:
            batch = torch.cat((batch, batch[:1].expand(width - size, *batch.shape[1:])))
        *waves, valid = graph(batch)
        if not bool(valid):
            raise FloatingPointError('Invalid paired restoration')
        decisions.append(classify(teacher, [wave[:size] for wave in waves], size, validation.CLASSES_PER_SIDE[side]))
    return np.concatenate(decisions, axis=1)


def worker(runtime, shard):
    rt, project, root = spec(runtime)
    side = shard.split('-')[0]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[shard]):
        raise ValueError('Expected the registered GPU assignment')
    numerical_policy()
    _, _, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    from leo_practical import channel
    spawn.insert(0, str(Path(channel.__file__).resolve().parents[1]))
    old, (source, metadata, all_rows) = prior_and_panel(project, side)
    rows = partition(all_rows, side)[shard]
    _, ids, rx, days = metadata
    arms = models(project, side)
    teacher = route.joint.source_teacher(rt, side)
    graph = GraphCache(lambda iq: paired_outputs(iq, arms), validator=validate_native_iq)
    smoke(project, side, old, metadata, arms, graph, teacher)
    print('PRACTICAL_MERGE_REPLICATION_SMOKE', shard, 'PASS', flush=True)

    started, predictions = time.monotonic(), []
    base_paths = sys.path[:]
    try:
        sys.path[:] = spawn
        context = multiprocessing.get_context('spawn')
        with context.Pool(SIM_WORKERS[side], initializer=views.initialize, initargs=(str(source), side)) as pool:
            for view in VIEWS:
                tasks = ((view, rows[i:i+panel.VIEW_CHUNK].tolist()) for i in range(0, len(rows), panel.VIEW_CHUNK))
                chunks = []
                for i, values in enumerate(pool.imap(views.render_chunk, tasks, chunksize=1), start=1):
                    chunks.append(predict_chunk(values, side, graph, teacher))
                    if i % 10 == 0:
                        print('PRACTICAL_MERGE_REPLICATION_BATCHES', shard, view, i * panel.VIEW_CHUNK, len(rows), flush=True)
                decisions = np.concatenate(chunks, axis=1)
                if decisions.shape != (len(MODES), len(rows)):
                    raise ValueError('Incomplete source shard view')
                predictions.append(decisions)
                print('PRACTICAL_MERGE_REPLICATION_VIEW', shard, view, len(rows), flush=True)
    finally:
        sys.path[:] = base_paths

    folder = root / shard
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids[rows], rx=rx[rows], days=days[rows], decisions=np.stack(predictions))
    write(folder / 'predictions-frozen.json', dict(status=f'{STATUS}_FROZEN', dataset=side, shard=shard,
          source_role='V', count=len(rows), views=list(VIEWS), modes=list(MODES), code_commit=rt['code_commit'],
          candidate_commit=MERGE_COMMIT, source_truth_reads=0, target_reads=0, optimizer_steps=0,
          elapsed_seconds=time.monotonic()-started))


def frozen(project, root, side, code):
    _, (_, metadata, all_rows) = prior_and_panel(project, side)
    _, ids, rx, days = metadata
    predictions = []
    for shard, rows in partition(all_rows, side).items():
        folder = root / shard
        proof = read(folder / 'predictions-frozen.json')
        expected = dict(status=f'{STATUS}_FROZEN', dataset=side, shard=shard, source_role='V', count=len(rows),
                        views=list(VIEWS), modes=list(MODES), code_commit=code, candidate_commit=MERGE_COMMIT,
                        source_truth_reads=0, target_reads=0, optimizer_steps=0)
        if any(proof.get(key) != value for key, value in expected.items()):
            raise ValueError('Incomplete frozen source shard manifest')
        with np.load(folder / 'source-predictions.npz', allow_pickle=False) as data:
            if not all(np.array_equal(data[key], values[rows])
                       for key, values in zip(('ids', 'rx', 'days'), (ids, rx, days), strict=True)):
                raise ValueError('Source shard differs from its registered physical packets')
            decisions = data['decisions']
        if (decisions.shape != (len(VIEWS), len(MODES), len(rows)) or decisions.dtype != np.int16
                or decisions.min() < 0 or decisions.max() >= validation.CLASSES_PER_SIDE[side]):
            raise ValueError('Invalid or incomplete frozen source decisions')
        predictions.append(decisions)
    return ids[all_rows], rx[all_rows], days[all_rows], np.concatenate(predictions, axis=2)


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root / 'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Both source matrices must be frozen before independent CPU truth scoring')
    complete = {side: frozen(project, root, side, rt['code_commit']) for side in SHARDS}
    for side, (ids, rx, days, predicted) in complete.items():
        truth = validation.source_truth(project, side, ids, rx)
        values = summarize(predicted, truth, rx, days, MODES, draws=DRAWS, seed=SEED)
        write(root / f'{side}-source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side,
              truth_last=True, target_reads=0, optimizer_steps=0, scores=values,
              meets_source_threshold=panel.parent.stage.qualifies(values)))


def dispatch(runtime):
    rt, project, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in SHARDS:
            frozen(project, root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                           env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        results = {side: read(root / f'{side}-source-scores.json') for side in SHARDS}
        if any(row['status'] != f'{STATUS}_SCORED' or not row['truth_last'] for row in results.values()):
            raise ValueError('Missing independent source scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    atomic(root / 'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, optimizer_steps=0,
           meets_source_threshold={side: row['meets_source_threshold'] for side, row in results.items()}))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        action = actions.add_parser(name)
        action.add_argument('runtime', type=Path)
        if name == 'worker':
            action.add_argument('shard', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)

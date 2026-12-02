"""Compare frozen shared restorers on the registered, disjoint expanded source V."""

import argparse
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.pamf_lora_main import unified_overlap_spectral_source as cache
from experiments.pamf_lora_main import unified_practical_merge_replication as archive
from experiments.pamf_lora_main import unified_radial_proposal_source as recent
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_radial_proposal import RadialProposalFusion
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-expanded-frozen-source-s2026122311-r01'
MODULE = 'experiments.pamf_lora_main.unified_expanded_frozen_comparison'
STATUS = 'SOURCE_PRACTICAL_EXPANDED_FROZEN'
ARCHIVE_COMMIT = '995293f6226c6cc950338c222e1278627d53961a'
CANDIDATE_COMMIT = 'c2083aaa3d00efd8ac3bbbb21fde7e48c8177aeb'
GPUS = {'lora-0': 3, 'lora-1': 5, 'lora-2': 0, 'wisig-0': 1, 'wisig-1': 7}
SIDES = ('lora', 'wisig')
SIM_WORKERS = {'lora': 4, 'wisig': 2}
READOUTS = ('packet_detail_gate', 'dual_amplitude_proposal')
MODES = (*archive.MODES, *READOUTS)
SEED, DRAWS = 2026122311, 2000
VIEWS, BATCH = archive.VIEWS, archive.BATCH
read, write, route = recent.read, recent.write, recent.route
validation, observations = archive.validation, archive.views


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable expanded source comparison')
    return rt, project, root


def partition(rows, side):
    keys = [shard for shard in GPUS if shard.startswith(f'{side}-')]
    return dict(zip(keys, np.array_split(rows, len(keys)), strict=True))


def registered_panel(project, side):
    old_root = project/'runs'/archive.RUN
    state = read(old_root/'state.json')
    if state['status'] != f'{archive.STATUS}_SCORED' or not state['truth_last'] or state['target_reads'] != 0:
        raise ValueError('Expected the completed larger source comparison')
    base = archive.frozen(project, old_root, side, ARCHIVE_COMMIT)
    _, (source, metadata, rows) = archive.prior_and_panel(project, side)
    physical = metadata[1:]
    if any(not np.array_equal(actual, expected[rows]) for actual, expected in zip(base[:3], physical, strict=True)):
        raise ValueError('Expanded control and blind source order differ')
    candidate = recent.frozen(project/'runs'/recent.RUN, side, CANDIDATE_COMMIT)
    if np.intersect1d(candidate[0], base[0]).size:
        raise ValueError('Expanded comparison overlaps the recent source panel')
    return source, metadata, rows, base, candidate


def load_candidate(project, side):
    folder = project/'runs'/recent.RUN/side
    recent.fit_frozen(folder, side, CANDIDATE_COMMIT)
    saved = torch.load(folder/'head.pt', weights_only=True, map_location='cpu')
    if saved['proof'] != read(folder/'fit.json'):
        raise ValueError('Expected the previously frozen amplitude proposal')
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = recent.stage.matched.stage.load_anchor(project, side)
    wrapper = PracticalDualExchange(fixed, anchor).cuda()
    wrapper.fusion = RadialProposalFusion().cuda()
    wrapper.fusion.load_state_dict(saved['weights'])
    return wrapper.eval().requires_grad_(False)


def waves(native, wrapper):
    raw = complex_iq(native) if native.ndim == 3 else native
    inputs, valid = wrapper.prepare(raw)
    context = wrapper.fusion.prepare(*inputs)
    observed, dual = wrapper.fusion.propose(context)
    return (inputs.reference, context.prior, observed, dual, valid)


def classify(teacher, outputs, size, classes):
    logits = teacher(torch.cat(outputs))
    if logits.shape != (len(outputs)*size, classes) or not bool(logits.isfinite().all()):
        raise ValueError('Malformed frozen source recognition output')
    return np.asarray(logits.argmax(1).reshape(len(outputs), size).cpu().tolist(), dtype=np.int16)


@torch.no_grad()
def smoke(rt, project, side, metadata, small, wrapper, graph, teacher):
    cached = project/'runs'/cache.RUN/side/'source-v-branches'
    contract = cache.v_contract(rt, side, small[0])
    iw, ids, rx, days = metadata
    row = int(validation.aligned_rows(small[0][:1], ids)[0])
    for scene in VIEWS:
        frame = cache.load_scene(cached/f'{scene}.pt', contract, scene, 'cpu')
        replay = observations.render(side, iw[row], row, ids[row], rx[row], days[row], scene)
        saved = archive.panel.prior.native_tensor(replay[None])
        saved = complex_iq(saved) if side == 'wisig' else saved
        torch.testing.assert_close(saved[0], frame.received[0], rtol=0, atol=0)
        if scene == VIEWS[-1]:
            signal = frame.received[:BATCH[side]].cuda()
            strong_cache = frame.reference[:BATCH[side]].cuda()
    native = signal if side == 'lora' else pair(signal)
    strong, prior, observed, dual, valid = graph(native)
    actual = wrapper(native)
    if not bool(valid) or actual.shape != native.shape or actual.dtype != native.dtype:
        raise ValueError('The frozen recovery failed its native smoke')
    torch.testing.assert_close(actual, dual if side == 'lora' else pair(dual), rtol=1.e-5, atol=1.e-6)
    torch.testing.assert_close(strong, strong_cache, rtol=1.e-5, atol=1.e-6)
    classes, width = validation.CLASSES_PER_SIDE[side], len(native)
    now = classify(teacher, (strong, observed, dual), width, classes)
    indexes = [recent.MODES.index(key) for key in ('full', 'observed_amplitude_proposal', READOUTS[1])]
    if not np.array_equal(now, small[3][-1, indexes, :width]):
        raise ValueError('Frozen amplitude proposal differs from the prior source scores')
    prior_decisions = classify(teacher, (prior,), width, classes)[0]
    if not np.array_equal(prior_decisions, small[3][-1, recent.MODES.index(READOUTS[0]), :width]):
        raise ValueError('Frozen packet gate differs from its prior source score')


@torch.no_grad()
def predict_chunk(values, side, graph, teacher):
    native = archive.panel.prior.native_tensor(values).cuda()
    width = BATCH[side]
    predictions = []
    for batch in native.split(width):
        n = len(batch)
        if n != width:
            batch = torch.cat((batch, batch[:1].expand(width-n, *batch.shape[1:])))
        strong, prior, observed, dual, valid = graph(batch)
        if not bool(valid & prior.isfinite().all() & dual.isfinite().all()):
            raise FloatingPointError('Invalid frozen amplitude prediction')
        predictions.append(classify(teacher, (prior[:n], dual[:n]), n, validation.CLASSES_PER_SIDE[side]))
    return np.concatenate(predictions, axis=1)


def worker(runtime, shard):
    rt, project, root = spec(runtime)
    side = shard.split('-')[0]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[shard]):
        raise ValueError('Unexpected GPU for the expanded source shard')
    numerical_policy()
    _, _, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    from leo_practical import channel
    spawn.insert(0, str(Path(channel.__file__).resolve().parents[1]))
    source, metadata, all_rows, _, small = registered_panel(project, side)
    rows = partition(all_rows, side)[shard]
    _, ids, rx, days = metadata
    wrapper = load_candidate(project, side)
    teacher = route.joint.source_teacher(rt, side)
    graph = GraphCache(lambda native: waves(native, wrapper), validator=validate_native_iq)
    smoke(rt, project, side, metadata, small, wrapper, graph, teacher)
    print('EXPANDED_FROZEN_NATIVE_SMOKE', shard, 'PASS', flush=True)

    started, completed = time.monotonic(), []
    parent_imports = sys.path[:]
    try:
        sys.path[:] = spawn
        with multiprocessing.get_context('spawn').Pool(SIM_WORKERS[side], initializer=observations.initialize,
                initargs=(str(source), side)) as pool:
            for view in VIEWS:
                chunks = []
                tasks = ((view, rows[i:i+archive.panel.VIEW_CHUNK].tolist())
                         for i in range(0, len(rows), archive.panel.VIEW_CHUNK))
                for index, values in enumerate(pool.imap(observations.render_chunk, tasks, chunksize=1), start=1):
                    chunks.append(predict_chunk(values, side, graph, teacher))
                    if index % 10 == 0:
                        done = min(index*archive.panel.VIEW_CHUNK, len(rows))
                        print('EXPANDED_FROZEN_BATCH', shard, view, done, len(rows), flush=True)
                predictions = np.concatenate(chunks, axis=1)
                if predictions.shape != (len(READOUTS), len(rows)):
                    raise ValueError('Incomplete expanded prediction view')
                completed.append(predictions)
                print('EXPANDED_FROZEN_VIEW', shard, view, len(rows), flush=True)
    finally:
        sys.path[:] = parent_imports

    folder = root/shard
    with (folder/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids[rows], rx=rx[rows], days=days[rows], predictions=np.stack(completed))
    write(folder/'predictions-frozen.json', dict(status=f'{STATUS}_FROZEN', dataset=side, shard=shard,
        source_role='V', count=len(rows), views=list(VIEWS), modes=list(READOUTS), code_commit=rt['code_commit'],
        candidate_commit=CANDIDATE_COMMIT, optimizer_steps=0, source_truth_reads=0, target_reads=0,
        smoke_passed=True, elapsed_seconds=time.monotonic()-started))


def frozen(project, root, side, code):
    _, metadata, all_rows, base, _ = registered_panel(project, side)
    predictions = []
    for shard, rows in partition(all_rows, side).items():
        folder = root/shard
        proof = read(folder/'predictions-frozen.json')
        expected = dict(status=f'{STATUS}_FROZEN', dataset=side, shard=shard, source_role='V', count=len(rows),
            views=list(VIEWS), modes=list(READOUTS), code_commit=code, candidate_commit=CANDIDATE_COMMIT,
            optimizer_steps=0, source_truth_reads=0, target_reads=0, smoke_passed=True)
        if any(proof.get(k) != v for k,v in expected.items()):
            raise ValueError('Missing an expanded blind prediction shard')
        with np.load(folder/'source-predictions.npz', allow_pickle=False) as data:
            if any(not np.array_equal(data[key], values[rows]) for key, values in zip(('ids','rx','days'), metadata[1:], strict=True)):
                raise ValueError('Expanded shard predictions differ from the physical order')
            decisions = data['predictions']
        if (decisions.shape != (len(VIEWS), len(READOUTS), len(rows)) or decisions.dtype != np.int16
                or decisions.min() < 0 or decisions.max() >= validation.CLASSES_PER_SIDE[side]):
            raise ValueError('Invalid expanded shard decision matrix')
        predictions.append(decisions)
    return (*base[:3], np.concatenate((base[3], np.concatenate(predictions, axis=2)), axis=1))


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Expanded source truth requires all complete blind matrices')
    complete = {side: frozen(project, root, side, rt['code_commit']) for side in SIDES}
    for side, (ids, rx, days, predictions) in complete.items():
        truth = validation.source_truth(project, side, ids, rx)
        comparisons = {}
        for i, name in enumerate(MODES[1:], start=1):
            modes = MODES[:i+1]
            result = summarize(predictions[:, :i+1], truth, rx, days, modes, draws=DRAWS, seed=SEED)
            comparisons[name] = dict(scores=result, passes=archive.panel.parent.stage.qualifies(result))
        write(root/f'{side}-source-scores.json', dict(status=f'{STATUS}_SCORED', dataset=side, count=len(ids),
            truth_last=True, target_reads=0, optimizer_steps=0, compared_modes=list(MODES), comparisons=comparisons))


def dispatch(runtime):
    rt, project, root = spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in SIDES:
            frozen(project, root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status=f'{STATUS}_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)], check=True,
                env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        results = {side: read(root/f'{side}-source-scores.json') for side in SIDES}
        if any(row['status']!=f'{STATUS}_SCORED' or not row['truth_last'] for row in results.values()):
            raise ValueError('Missing independent expanded source scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: r['comparisons'][name]['passes'] for side,r in results.items()} for name in MODES[1:]}
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0, optimizer_steps=0, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch','worker','score'):
        cmd = commands.add_parser(action)
        cmd.add_argument('runtime', type=Path)
        if action == 'worker':
            cmd.add_argument('shard', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)

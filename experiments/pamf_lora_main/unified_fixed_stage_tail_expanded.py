"""Measure fixed stage, phase, and terminal-gain readouts on the registered source V."""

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
from experiments.pamf_lora_main import unified_expanded_frozen_comparison as expanded
from experiments.pamf_lora_main import unified_stage_tail_cascade_source as cascade
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_practical_dual_exchange import PracticalDualExchange
from experiments.pamf_lora_main.unified_stage_tail_cascade import stage_transfer, terminal_gain
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-fixed-stage-tail-expanded-source-s2026122331-r01'
MODULE = 'experiments.pamf_lora_main.unified_fixed_stage_tail_expanded'
STATUS = 'SOURCE_PRACTICAL_FIXED_STAGE_TAIL_EXPANDED'
EXPANDED_COMMIT = '5bfec9c7087e11c88e373cf4395517b777aa7331'
READOUTS = ('reference_phase_half', 'fixed_full_stage_tail', 'reference_phase_half_tail')
MODES = (*expanded.MODES, *READOUTS)
SEED, DRAWS = 2026122331, 2000
GPUS, SIDES, SIM_WORKERS = expanded.GPUS, expanded.SIDES, expanded.SIM_WORKERS
VIEWS, BATCH = expanded.VIEWS, expanded.BATCH
archive, route, observations = expanded.archive, expanded.route, expanded.observations
read, write, validation = expanded.read, expanded.write, expanded.validation


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project/'runs'/RUN:
        raise ValueError('Expected the immutable fixed stage and tail source run')
    return rt, project, root


def fixed_readouts(reference, staged, terminal):
    reference_phase = stage_transfer(reference, staged, 1., 0.)
    multiplier = 1. + terminal_gain(reference, terminal)
    return reference_phase, staged * multiplier, reference_phase * multiplier


def branches(native, wrapper, components):
    raw = complex_iq(native) if native.ndim == 3 else native
    inputs, valid = wrapper.prepare(raw)
    staged, stage_valid = components.stage_branch.selected(raw)
    context = components.tail.prepare(*inputs)
    _, packet_strength = components.tail.strengths(context)
    terminal = components.tail.apply(context, packet_strength)
    return inputs.reference, staged, terminal, valid & stage_valid


def waves(native, wrapper, components):
    reference, staged, terminal, valid = branches(native, wrapper, components)
    first, second, third = fixed_readouts(reference, staged, terminal)
    finite = first.isfinite().all() & second.isfinite().all() & third.isfinite().all()
    return first, second, third, valid & finite


@torch.no_grad()
def smoke(rt, project, side, metadata, small, wrapper, components, graph, teacher):
    cache = expanded.cache
    cached = project/'runs'/cache.RUN/side/'source-v-branches'
    contract = cache.v_contract(rt, side, small[0])
    iq, ids, rx, days = metadata
    row = int(validation.aligned_rows(small[0][:1], ids)[0])
    for view in VIEWS:
        frame = cache.load_scene(cached/f'{view}.pt', contract, view, 'cpu')
        replay = observations.render(side, iq[row], row, ids[row], rx[row], days[row], view)
        observed = archive.panel.prior.native_tensor(replay[None])
        observed = complex_iq(observed) if side == 'wisig' else observed
        torch.testing.assert_close(observed[0], frame.received[0], rtol=0, atol=0)

    width = BATCH[side]
    native = frame.received[:width].cuda()
    native = native if side == 'lora' else pair(native)
    validate_native_iq(native)
    reference, staged, terminal, valid = branches(native, wrapper, components)
    torch.testing.assert_close(reference, frame.reference[:width].cuda(), rtol=1.e-5, atol=1.e-6)
    staged_native = staged if side == 'lora' else pair(staged)
    torch.testing.assert_close(components.stage_branch(native), staged_native, rtol=1.e-5, atol=1.e-6)
    original = expanded.classify(teacher, (reference, staged, terminal), width, validation.CLASSES_PER_SIDE[side])
    parent_names = ('full', 'half_strength_merge', 'packet_detail_gate')
    columns = [expanded.recent.MODES.index(name) for name in parent_names]
    if not bool(valid) or not np.array_equal(original, small[3][-1, columns, :width]):
        raise ValueError('Frozen parents differ from the prior same-packet source predictions')

    first, second, third, graph_valid = graph(native)
    expected = fixed_readouts(reference, staged, terminal)
    if not bool(graph_valid):
        raise ValueError('Fixed stage and tail graph returned invalid IQ')
    for output, comparison in zip((first, second, third), expected, strict=True):
        actual = output if side == 'lora' else pair(output)
        if actual.shape != native.shape or actual.dtype != native.dtype:
            raise ValueError('Fixed stage and tail changed its native IQ interface')
        torch.testing.assert_close(output, comparison, rtol=1.e-5, atol=1.e-6)


@torch.no_grad()
def predict_chunk(values, side, graph, teacher):
    native = archive.panel.prior.native_tensor(values).cuda()
    width = BATCH[side]
    predictions = []
    for batch in native.split(width):
        n = len(batch)
        if n != width:
            batch = torch.cat((batch, batch[:1].expand(width-n, *batch.shape[1:])))
        first, second, third, valid = graph(batch)
        if not bool(valid):
            raise FloatingPointError('Invalid fixed stage and tail prediction')
        outputs = (first[:n], second[:n], third[:n])
        predictions.append(expanded.classify(teacher, outputs, n, validation.CLASSES_PER_SIDE[side]))
    return np.concatenate(predictions, axis=1)


def predict_views(source, rows, side, shard, spawn, graph, teacher):
    parent_imports = sys.path[:]
    completed = []
    try:
        sys.path[:] = spawn
        with multiprocessing.get_context('spawn').Pool(SIM_WORKERS[side], initializer=observations.initialize,
                initargs=(str(source), side)) as pool:
            for view in VIEWS:
                chunks = []
                width = archive.panel.VIEW_CHUNK
                tasks = ((view, rows[i:i+width].tolist()) for i in range(0, len(rows), width))
                for index, values in enumerate(pool.imap(observations.render_chunk, tasks, chunksize=1), start=1):
                    chunks.append(predict_chunk(values, side, graph, teacher))
                    if index % 10 == 0:
                        print('FIXED_STAGE_TAIL_BATCH', shard, view, min(index*width, len(rows)), len(rows), flush=True)
                predictions = np.concatenate(chunks, axis=1)
                if predictions.shape != (len(READOUTS), len(rows)):
                    raise ValueError('Incomplete fixed stage and tail prediction view')
                completed.append(predictions)
                print('FIXED_STAGE_TAIL_VIEW', shard, view, len(rows), flush=True)
    finally:
        sys.path[:] = parent_imports
    return np.stack(completed)


def shard_identity(side, shard, count, code):
    return dict(status=f'{STATUS}_FROZEN', dataset=side, shard=shard, source_role='V', count=count,
        views=list(VIEWS), modes=list(READOUTS), code_commit=code, expanded_commit=EXPANDED_COMMIT,
        half_commit=archive.MERGE_COMMIT, tail_commit=cascade.TAIL_COMMIT, optimizer_steps=0,
        source_truth_reads=0, target_reads=0, smoke_passed=True)


def worker(runtime, shard):
    rt, project, root = spec(runtime)
    side = shard.split('-')[0]
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[shard]):
        raise ValueError('Unexpected GPU for the fixed stage and tail shard')
    numerical_policy()
    _, _, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    from leo_practical import channel
    spawn.insert(0, str(Path(channel.__file__).resolve().parents[1]))
    source, metadata, all_rows, _, small = expanded.registered_panel(project, side)
    rows = expanded.partition(all_rows, side)[shard]
    _, ids, rx, days = metadata
    fixed = route.load_model(project, side, torch.device('cuda'))
    anchor = cascade.stage.matched.stage.load_anchor(project, side)
    wrapper = PracticalDualExchange(fixed, anchor).cuda().eval().requires_grad_(False)
    components = cascade.load_components(project, side, fixed, anchor).eval().requires_grad_(False)
    teacher = route.joint.source_teacher(rt, side)
    graph = GraphCache(lambda native: waves(native, wrapper, components), validator=validate_native_iq)
    smoke(rt, project, side, metadata, small, wrapper, components, graph, teacher)
    print('FIXED_STAGE_TAIL_NATIVE_SMOKE', shard, 'PASS', flush=True)

    started = time.monotonic()
    decisions = predict_views(source, rows, side, shard, spawn, graph, teacher)
    folder = root/shard
    with (folder/'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids[rows], rx=rx[rows], days=days[rows], predictions=decisions)
    write(folder/'predictions-frozen.json', dict(shard_identity(side, shard, len(rows), rt['code_commit']),
        elapsed_seconds=time.monotonic()-started))


def frozen(project, root, side, code):
    archived_root = project/'runs'/expanded.RUN
    state = read(archived_root/'state.json')
    if state['status'] != f'{expanded.STATUS}_SCORED' or not state['truth_last'] or state['target_reads'] != 0:
        raise ValueError('Expected completed expanded source control predictions')
    controls = expanded.frozen(project, archived_root, side, EXPANDED_COMMIT)
    predictions = []
    for shard, rows in expanded.partition(np.arange(len(controls[0])), side).items():
        folder = root/shard
        proof = read(folder/'predictions-frozen.json')
        expected = shard_identity(side, shard, len(rows), code)
        if any(proof.get(key) != value for key, value in expected.items()):
            raise ValueError('Missing a blind fixed stage and tail shard')
        with np.load(folder/'source-predictions.npz', allow_pickle=False) as data:
            if any(not np.array_equal(data[key], values[rows]) for key, values in zip(('ids','rx','days'), controls[:3], strict=True)):
                raise ValueError('Fixed stage and tail shard differs from the physical order')
            decisions = data['predictions']
        if (decisions.shape != (len(VIEWS), len(READOUTS), len(rows)) or decisions.dtype != np.int16
                or decisions.min() < 0 or decisions.max() >= validation.CLASSES_PER_SIDE[side]):
            raise ValueError('Invalid fixed stage and tail decision matrix')
        predictions.append(decisions)
    return (*controls[:3], np.concatenate((controls[3], np.concatenate(predictions, axis=2)), axis=1))


def score(runtime):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != f'{STATUS}_FROZEN':
        raise ValueError('Source truth requires all complete blind fixed stage and tail matrices')
    complete = {side: frozen(project, root, side, rt['code_commit']) for side in SIDES}
    for side, (ids, rx, days, predictions) in complete.items():
        truth = validation.source_truth(project, side, ids, rx)
        comparisons = {}
        for name in READOUTS:
            modes = (*expanded.MODES, *READOUTS[:2], name) if name == READOUTS[-1] else (*expanded.MODES, name)
            columns = [MODES.index(mode) for mode in modes]
            result = summarize(predictions[:, columns], truth, rx, days, modes, draws=DRAWS, seed=SEED)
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
        if any(r['status'] != f'{STATUS}_SCORED' or not r['truth_last'] for r in results.values()):
            raise ValueError('Missing independent fixed stage and tail scores')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status=f'{STATUS}_SCORING_FAILED', target_reads=0))
        raise
    passes = {name: {side: r['comparisons'][name]['passes'] for side, r in results.items()} for name in READOUTS}
    atomic(root/'state.json', dict(status=f'{STATUS}_SCORED', truth_last=True, target_reads=0,
        optimizer_steps=0, passes=passes))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for action in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(action)
        command.add_argument('runtime', type=Path)
        if action == 'worker':
            command.add_argument('shard', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)

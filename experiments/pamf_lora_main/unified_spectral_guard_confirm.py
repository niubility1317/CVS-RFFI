"""Confirm the locked native spectrum guard on the remaining source V packets."""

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
from experiments.pamf_lora_main import unified_native_iq_guard_source as prior
from experiments.pamf_lora_main import unified_spectral_guard_views as observations
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_coarse_fusion import UnifiedCoarseFusion
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_lora_main.unified_native_iq_guard import SpectrumGuard
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq


RUN = '20261201-phase1-unified-spectral-guard-confirm-source-s2026120341-r01'
MODULE = 'experiments.pamf_lora_main.unified_spectral_guard_confirm'
IQ_GUARD_COMMIT = '31e88eb07df18d48a4d3fca6165e78fb007b4884'
FIRST_V_COMMIT = '9f8455cbdd7e23f9a37220a94b28c4dd90112733'
COUNT = {'lora': 10500, 'wisig': 25200}
SIM_WORKERS = {'lora': 10, 'wisig': 6}
VIEW_CHUNK = 160
MODES = ('full', 'spectral_guard')
parent = prior.parent
validation = parent.stage.validation
route = validation.route
GPUS, BATCH, VIEWS = parent.GPUS, parent.BATCH, parent.VIEWS
read, write = prior.read, prior.write


def runtime_spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the immutable expanded source confirmation')
    return rt, project, root


def load_guard(project, side, device):
    previous = project / 'runs' / prior.RUN
    if read(previous / 'state.json')['status'] != 'SOURCE_IQ_GUARD_SCORED':
        raise ValueError('The source-U threshold release is incomplete')
    prior.frozen(previous, side, IQ_GUARD_COMMIT)
    stats = read(previous / side / 'thresholds.json')
    expected = dict(dataset=side, source_role='U_s', source_cache=prior.cache.RUN, source_packets=2560,
                    source_truth_reads=0, target_reads=0, feature_order=list(prior.FEATURES),
                    quantiles=list(prior.QUANTILES))
    if any(stats.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected source-U threshold identity')
    bounds = [stats['values'][i][2] for i in (1, 3)]
    anchor = parent.stage.load_anchor(project, side)
    fixed = route.load_model(project, side, device)
    fitted = project / 'runs' / parent.HARD_RUN / side
    proof = read(fitted / 'fit.json')
    expected = dict(status='SOURCE_COARSE_FROZEN', code_commit=prior.HARD_COMMIT, dataset=side,
                    anchor=anchor, source_v_reads=0, source_tx_reads=0, target_reads=0, reader_updated=False,
                    source_fit_cache=prior.cache.RUN, steps=480, parameters=7060)
    if any(proof.get(k) != v for k, v in expected.items()):
        raise ValueError('Unexpected hard-pair checkpoint origin')
    state = torch.load(fitted / 'correction.pt', map_location='cpu', weights_only=True)
    if state['proof'] != proof:
        raise ValueError('Hard-pair weight provenance differs from the registered fit')
    model = UnifiedCoarseFusion(fixed, anchor)
    model.correction.load_state_dict(state['correction'], strict=True)
    return SpectrumGuard(model, bounds).to(device).eval().requires_grad_(False)


def source_panel(project, side, hard):
    exclusions = [hard[0]]
    if side == 'lora':
        root = validation.lora_source(project)
        original = validation.frozen_prediction(project / 'runs' / validation.RUN, side, FIRST_V_COMMIT, arrays=True)
        exclusions.append(original[0])
    else:
        root = project / observations.WISIG_LOCATION
    panel = observations.open_source(root, side)
    _, ids, rx, days = panel
    rows = observations.select_rows(ids, exclusions)
    if not validation.valid_ids(ids[rows], COUNT[side]):
        raise ValueError('The expanded source panel does not match the preregistered count')
    sessions, counts = np.unique(np.stack((rx[rows], days[rows]), axis=1), axis=0, return_counts=True)
    expected_sessions, expected_count = (5, 2100) if side == 'lora' else (15, 1680)
    if len(sessions) != expected_sessions or not np.all(counts == expected_count):
        raise ValueError('The remaining source panel does not match registered session sizes')
    return root, panel, rows


def apply_teacher(teacher, values):
    return teacher(complex_iq(values) if values.ndim == 3 else values)


@torch.no_grad()
def smoke(project, side, panel, hard, guard, graph, teacher):
    native = prior.source_observations(project, side, hard)
    iq, ids, rx, days = panel
    i = int(validation.aligned_rows(hard[0][:1], ids)[0])
    for view in VIEWS:
        synthesized = observations.render(side, iq[i], i, ids[i], rx[i], days[i], view)
        saved = validation.load_array(native, view)[:1]
        if not np.array_equal(synthesized[None], saved):
            raise ValueError(f'{side} {view} cannot replay the existing source observation')
    raw = prior.native_tensor(validation.load_array(native, VIEWS[-1])[:BATCH[side]]).cuda()
    reference, candidate, valid = graph(raw)
    expected = (reference, candidate)
    direct = (guard.reference_output(raw), guard.learned(raw))
    for actual, control in zip(direct, expected, strict=True):
        torch.testing.assert_close(actual, control, rtol=2.e-5, atol=2.e-6)
    active = guard.enabled(raw)
    shape = (len(raw),) + (1,) * (raw.ndim - 1)
    torch.testing.assert_close(guard(raw), torch.where(active.reshape(shape), candidate, reference),
                               rtol=5.e-4, atol=2.e-4)
    logits = apply_teacher(teacher, torch.cat(expected)).argmax(1).reshape(2, len(raw))
    if not bool(valid) or not np.array_equal(np.asarray(logits.cpu().tolist()), hard[3][-1, :, :len(raw)]):
        raise ValueError('The live real-checkpoint pair differs from the frozen source comparison')
    print('SPECTRAL_CONFIRM_NATIVE_SMOKE', side, 'PASS', flush=True)


@torch.no_grad()
def predict_chunk(values, side, guard, graph, teacher):
    native = prior.native_tensor(values).cuda()
    active = guard.enabled(native)
    use = np.asarray(active.cpu().tolist(), dtype=bool)
    predictions = np.full((2, len(native)), -1, dtype=np.int16)
    if not use.any():
        return predictions, use
    width = BATCH[side]
    arms = []
    for batch in native[active].split(width):
        size = len(batch)
        if size != width:
            batch = torch.cat((batch, batch[:1].expand(width-size, *batch.shape[1:])))
        fixed, edited, valid = graph(batch)
        if not bool(valid):
            raise FloatingPointError('Invalid guarded paired waveform')
        scores = apply_teacher(teacher, torch.cat((fixed[:size], edited[:size])))
        if scores.shape != (2 * size, validation.CLASSES_PER_SIDE[side]) or not bool(scores.isfinite().all()):
            raise ValueError('Unexpected frozen reader outputs')
        arms.append(np.asarray(scores.argmax(1).reshape(2, size).cpu().tolist(), dtype=np.int16))
    predictions[:, use] = np.concatenate(arms, axis=1)
    return predictions, use


def worker(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the preregistered physical GPU')
    numerical_policy()
    _, _, spawn = route.joint.window_screen.source_with_spawn_path(rt, side)
    from leo_practical import channel
    spawn.insert(0, str(Path(channel.__file__).resolve().parents[1]))
    teacher = route.joint.source_teacher(rt, side)
    guard = load_guard(project, side, torch.device('cuda'))
    previous = parent.frozen(project / 'runs' / parent.HARD_RUN, side, prior.HARD_COMMIT)
    source, panel, rows = source_panel(project, side, previous)
    graph = GraphCache(guard.pair_outputs, validator=validate_native_iq)
    smoke(project, side, panel, previous, guard, graph, teacher)
    _, ids, rx, days = panel
    predictions, masks = [], []
    base_paths = sys.path[:]
    started = time.monotonic()
    try:
        sys.path[:] = spawn
        context = multiprocessing.get_context('spawn')
        with context.Pool(SIM_WORKERS[side], initializer=observations.initialize, initargs=(str(source), side)) as pool:
            for view in VIEWS:
                sizes, result, flags = 0, [], []
                tasks = ((view, rows[i:i+VIEW_CHUNK].tolist()) for i in range(0, len(rows), VIEW_CHUNK))
                for values in pool.imap(observations.render_chunk, tasks, chunksize=1):
                    pred, active = predict_chunk(values, side, guard, graph, teacher)
                    sizes += len(active)
                    result.append(pred)
                    flags.append(active)
                    if sizes % (VIEW_CHUNK * 20) == 0:
                        print('SPECTRAL_CONFIRM_BATCHES', side, view, sizes, len(rows), flush=True)
                if sizes != len(rows):
                    raise ValueError('Missing expanded source observations')
                mask = np.concatenate(flags)
                predictions.append(np.concatenate(result, axis=1))
                masks.append(mask)
                print('SPECTRAL_CONFIRM_VIEW', side, view, sizes, int(mask.sum()), flush=True)
    finally:
        sys.path[:] = base_paths
    folder = root / side
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids[rows], rx=rx[rows], days=days[rows],
                 decisions=np.stack(predictions), active=np.stack(masks))
    write(folder / 'predictions-frozen.json', dict(status='SOURCE_SPECTRAL_GUARD_FROZEN',
          dataset=side, source_role='V', count=len(rows), views=list(VIEWS), modes=list(MODES),
          source_truth_reads=0, target_reads=0, optimizer_steps=0, code_commit=rt['code_commit'],
          guard_thresholds=guard.limits.cpu().tolist(), equal_for_inactive=True,
          elapsed_seconds=time.monotonic()-started, active_counts=[int(mask.sum()) for mask in masks]))


def frozen(root, side, commit):
    folder = root / side
    proof = read(folder / 'predictions-frozen.json')
    expected = dict(status='SOURCE_SPECTRAL_GUARD_FROZEN', dataset=side, source_role='V', count=COUNT[side],
                    views=list(VIEWS), modes=list(MODES), code_commit=commit, source_truth_reads=0,
                    target_reads=0, optimizer_steps=0, equal_for_inactive=True)
    if any(proof.get(k) != v for k,v in expected.items()):
        raise ValueError('Incomplete expanded source prediction proof')
    with np.load(folder / 'source-predictions.npz', allow_pickle=False) as data:
        ids, rx, days, predictions, active = (data[k] for k in ('ids','rx','days','decisions','active'))
    n = COUNT[side]
    if (not validation.valid_ids(ids, n) or rx.shape != ids.shape or days.shape != ids.shape
            or predictions.shape != (len(VIEWS), 2, n) or predictions.dtype.kind != 'i'
            or active.shape != (len(VIEWS), n) or active.dtype != np.bool_):
        raise ValueError('Invalid expanded source prediction layout')
    invalid = (predictions < 0) | (predictions >= validation.CLASSES_PER_SIDE[side])
    if np.any(invalid & active[:, None]) or np.any((predictions != -1) & ~active[:, None]):
        raise ValueError('Active identities or exact-zero paired deltas are incomplete')
    return ids, rx, days, predictions


def score(runtime):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or read(root/'state.json')['status'] != 'SOURCE_SPECTRAL_GUARD_FROZEN':
        raise ValueError('Source truth requires both complete freezes and a CPU scorer')
    complete = {side:frozen(root, side, rt['code_commit']) for side in GPUS}
    for side, (ids, rx, days, predicted) in complete.items():
        truth = validation.source_truth(project, side, ids, rx)
        values = summarize(predicted, truth, rx, days, MODES, draws=2000, seed=2026120341)
        passes = parent.stage.qualifies(values)
        # Inactive cells already have an exact zero delta. They have no absolute score.
        del values['overall']['readouts']
        for groups in ('by_receiver','by_transmitter','by_day'):
            for record in values[groups].values():
                del record['readouts']
        write(root/side/'source-scores.json', dict(status='SOURCE_SPECTRAL_GUARD_SCORED', dataset=side,
              truth_last=True, target_reads=0, optimizer_steps=0, paired_only=True, passes=passes, scores=values))


def dispatch(runtime):
    rt, _, root = runtime_spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    atomic = route.joint.training.write_atomic
    try:
        for side in GPUS:
            frozen(root, side, rt['code_commit'])
        atomic(root/'state.json', dict(status='SOURCE_SPECTRAL_GUARD_FROZEN', target_reads=0))
        with (root/'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable,'-u','-m',MODULE,'score',str(runtime)], check=True,
                           env=dict(os.environ,CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                           stdout=log, stderr=subprocess.STDOUT)
        results = {side:read(root/side/'source-scores.json') for side in GPUS}
        if any(r['status'] != 'SOURCE_SPECTRAL_GUARD_SCORED' or not r['truth_last'] for r in results.values()):
            raise ValueError('Incomplete expanded source score')
    except (OSError, ValueError, subprocess.SubprocessError):
        atomic(root/'state.json', dict(status='SOURCE_SPECTRAL_GUARD_SCORING_FAILED', target_reads=0))
        raise
    qualifies = {side:row['passes'] for side,row in results.items()}
    atomic(root/'state.json', dict(status='SOURCE_SPECTRAL_GUARD_SCORED', truth_last=True, target_reads=0,
                                 optimizer_steps=0, qualifying=qualifies, common_candidate=all(qualifies.values())))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch','worker','score'):
        command = actions.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name == 'worker':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch':dispatch,'worker':worker,'score':score}[args.pop('action')](**args)

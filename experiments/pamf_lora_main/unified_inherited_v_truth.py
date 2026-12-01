"""Score frozen common recovery on the historical Phase1 source V panels."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import unified_inherited_routing_screen as route
from experiments.pamf_lora_main.data import CLASSES, SOURCE, VIEWS
from experiments.pamf_lora_main.dura_real_gain_fit import LORA_GAIN, WISIG_PARENT, as_complex
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_inherited_fusion import route_iq
from experiments.pamf_restoration.models import complex_iq, pair


MODULE = 'experiments.pamf_lora_main.unified_inherited_v_truth'
RUN = '20261201-phase1-unified-inherited-v-truth-s2026120201-r01'
WISIG_RELEASE = '20261125-phase1-wisig-native-fir-source-m4-r01-release'
WISIG_CACHE = '20261019-phase1-reception-restoration-selfsup-manysig-m6-r02'
WISIG_TRUTH = 'phase1_manysig_reference_20261019'
COUNT = {'lora': 300, 'wisig': 1800}
CLASSES_PER_SIDE = {'lora': len(CLASSES), 'wisig': 6}
GPUS, BATCH = route.GPUS, route.BATCH
READOUTS, MODES = route.READOUTS, route.MODES
BRANCHES = READOUTS[:3]


def lora_source(project):
    fit = read(project / 'runs' / LORA_GAIN / 'frequency_inphase_native' / 'fit-inputs.json')
    return Path(fit['source_root'])


def wisig_config(project):
    config = read(project / 'releases' / WISIG_RELEASE / 'runtime.json')
    cache = Path(config['source_root'])
    completion = read(cache / 'complete.json')
    if (cache != project / 'runs' / WISIG_CACHE / 'cache'
            or Path(config['parent_root']) != project / 'runs' / WISIG_PARENT
            or completion['status'] != 'RECEPTION_SOURCE_CACHE_COMPLETE'
            or completion['source_V_count'] != COUNT['wisig']
            or completion['TX_labels_read'] or completion['target_reads']
            or not completion['paired_full_residual']):
        raise ValueError('Expected the original truth-blind WiSig validation cache')
    return config, cache / 'validation_full'


def load_array(root, name):
    return np.load(root / f'{name}.npy', mmap_mode='r', allow_pickle=False)


def lora_views(reference, jobs, spawn_path, observe):
    yield 'clean', observe(np.stack([packet for _, _, packet in jobs]))
    imports = sys.path.copy()
    try:
        sys.path[:] = spawn_path
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn')) as pool:
            for scene in VIEWS[1:]:
                waves = pool.map(partial(reference.source_receive, scene), jobs, chunksize=8)
                yield scene, observe(np.stack(list(waves)))
    finally:
        sys.path[:] = imports


@torch.no_grad()
def readouts(model, teacher, raw, side, *, verify=False):
    blend, local, posterior, weights = route.parent.checked_forward(model, raw, side)
    outputs, choices = zip(*(route_iq(raw, local, posterior, weights, mode) for mode in MODES), strict=True)
    logits = teacher(torch.cat((raw, local, posterior, blend)))
    if logits.shape != (4 * len(raw), CLASSES_PER_SIDE[side]) or not bool(logits.isfinite().all()):
        raise ValueError('Invalid frozen native classifier logits')
    base = logits.argmax(1).reshape(4, len(raw))
    selected = torch.stack(choices)
    predictions = torch.cat((base, base.gather(0, selected)))
    if verify:
        direct = teacher(torch.cat(outputs)).argmax(1).reshape(len(MODES), len(raw))
        torch.testing.assert_close(predictions[4:], direct, rtol=0, atol=0)
        native = pair(raw) if side == 'wisig' else raw
        for mode, expected in zip(MODES, outputs, strict=True):
            output = model(native, routing=mode)
            if output.shape != native.shape or output.dtype != native.dtype:
                raise ValueError('Routed output differed from the native reference boundary')
            torch.testing.assert_close(complex_iq(output) if side == 'wisig' else output, expected, rtol=0, atol=0)
    return predictions, selected


def predict_batches(model, teacher, side, values):
    shape, dtype = ((COUNT[side], 8192), np.complex64) if side == 'lora' else ((COUNT[side], 2, 256), np.float32)
    if values.shape != shape or values.dtype != dtype:
        raise ValueError('Expected the registered native source V packet matrix')
    decisions, chosen = [], []
    for start in range(0, len(values), BATCH[side]):
        raw = as_complex(values[start:start + BATCH[side]])
        prediction, selected = readouts(model, teacher, raw, side)
        decisions.append(np.asarray(prediction.cpu().tolist(), dtype=np.int16))
        chosen.append(np.asarray(selected.cpu().tolist(), dtype=np.uint8))
    return np.concatenate(decisions, axis=1), np.concatenate(chosen, axis=1)


def runtime_spec(path):
    rt = read(path)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected the registered immutable source V diagnostic')
    return rt, project, root


def valid_ids(ids, count):
    return ids.shape == (count,) and ids.dtype.kind in 'iuUS' and len(set(ids.tolist())) == count


def worker(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Unexpected physical GPU for the validation worker')
    numerical_policy()
    u, u_ids, spawn_paths = route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = route.joint.source_teacher(rt, side)
    model = route.load_model(project, side, torch.device('cuda'))
    sample = route.joint.source_io.unit_iq(route.joint.source_io.packet_arrays(u, np.asarray(u_ids)[:2], side))
    readouts(model, teacher, sample, side, verify=True)
    print('SOURCE_V_REAL_CHECKPOINT_SMOKE', side, 'PASS', flush=True)
    started = time.monotonic()
    observe = partial(predict_batches, model, teacher, side)
    if side == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as reference

        source = lora_source(project)
        contract = reference.source_contract(source)
        rows, rx_indices, ids = reference.panel(source, contract)
        iq = reference.native(source, 'V', contract['counts']['V'])[rows]
        ids, rx = np.asarray(ids), np.asarray(SOURCE)[rx_indices]
        days = np.full(len(ids), 'unavailable')
        jobs = [(int(i), r, x) for i, r, x in zip(rows, rx, iq, strict=True)]
        views = lora_views(reference, jobs, spawn_paths, observe)
    else:
        _, cache = wisig_config(project)
        ids, rx, days = (load_array(cache, name) for name in ('physical_ids', 'rx', 'day'))
        if not np.all(load_array(cache, 'roles') == 'V'):
            raise ValueError('Unexpected role in the WiSig validation panel')
        views = ((scene, observe(load_array(cache, scene))) for scene in VIEWS)
    if not valid_ids(ids, COUNT[side]) or rx.shape != ids.shape or days.shape != ids.shape:
        raise ValueError('Invalid source V packet metadata')
    decisions, chosen = {}, {}
    for scene, (predictions, selections) in views:
        decisions[scene], chosen[scene] = predictions, selections
        print('SOURCE_V_PREDICTED', side, scene, len(ids), flush=True)
    folder = root / side
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, decisions=np.stack([decisions[x] for x in VIEWS]),
                 chosen=np.stack([chosen[x] for x in VIEWS]))
    write(folder / 'predictions-frozen.json', dict(
        status='SOURCE_V_PREDICTIONS_FROZEN', dataset=side, count=len(ids), views=list(VIEWS),
        readouts=list(READOUTS), source_truth_reads=0, target_reads=0, optimizer_steps=0,
        code_commit=rt['code_commit'], seconds=time.monotonic() - started))


def frozen_prediction(root, side, commit, *, arrays=False):
    folder = root / side
    proof = read(folder / 'predictions-frozen.json')
    expected = dict(status='SOURCE_V_PREDICTIONS_FROZEN', dataset=side, count=COUNT[side],
                    views=list(VIEWS), readouts=list(READOUTS), source_truth_reads=0,
                    target_reads=0, optimizer_steps=0, code_commit=commit)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Both truth-blind source V predictions must be complete')
    with np.load(folder / 'source-predictions.npz', allow_pickle=False) as data:
        ids, rx, days, decisions, chosen = (data[key] for key in ('ids', 'rx', 'days', 'decisions', 'chosen'))
    if (not valid_ids(ids, COUNT[side]) or rx.shape != ids.shape or days.shape != ids.shape
            or decisions.shape != (len(VIEWS), len(READOUTS), len(ids)) or decisions.dtype.kind != 'i'
            or decisions.min() < 0 or decisions.max() >= CLASSES_PER_SIDE[side]
            or chosen.shape != (len(VIEWS), len(MODES), len(ids)) or chosen.dtype.kind != 'u'
            or chosen.max() >= len(BRANCHES)
            or not np.array_equal(decisions[:, 4:], np.take_along_axis(decisions[:, :3], chosen, axis=1))):
        raise ValueError('Malformed or inconsistent frozen source V decisions')
    if arrays:
        return ids, rx, days, decisions, chosen


def aligned_rows(ids, physical_ids):
    lookup = {pid: index for index, pid in enumerate(physical_ids.tolist())}
    if len(lookup) != len(physical_ids):
        raise ValueError('Original source V contains duplicate physical IDs')
    return np.asarray([lookup[pid] for pid in ids.tolist()])


def source_truth(project, side, ids, receivers):
    if side == 'lora':
        with np.load(lora_source(project) / 'V_metadata.npz', allow_pickle=False) as metadata:
            rows = aligned_rows(ids, metadata['ids'])
            if not np.array_equal(receivers, np.asarray(SOURCE)[metadata['rx_i'][rows]]):
                raise ValueError('LoRa source V receivers do not match original packets')
            labels = metadata['y'][rows]
    else:
        config, _ = wisig_config(project)
        original = read(Path(config['parent_root']) / 'launch.json')['argv']
        source = Path(original[original.index('--source-cache') + 1])
        if source != project / 'data_caches' / WISIG_TRUTH / 'source_cache':
            raise ValueError('Expected the source V truth registered by the original WiSig reader')
        truth = source / 'V'
        rows = aligned_rows(ids, load_array(truth, 'physical_ids'))
        if not np.array_equal(receivers, load_array(truth, 'rx_i')[rows]):
            raise ValueError('WiSig source V receivers do not match original packets')
        labels = load_array(truth, 'labels')[rows]
    if labels.dtype.kind not in 'iu' or labels.shape != ids.shape or labels.min() < 0 or labels.max() >= CLASSES_PER_SIDE[side]:
        raise ValueError('Unexpected source V classifier label indices')
    return labels


def oracle(decisions, labels, side):
    hits = decisions == labels[None, None, :]
    reference = hits[:, READOUTS.index(route.CONTROLS[side])]
    any_branch = hits[:, :3].any(axis=1)
    candidate = hits[:, -1]
    return {scene: dict(correct=int(good.sum()), extra_on_reference_misses=int((good & ~ref).sum()),
                       extra_on_candidate_misses=int((good & ~test).sum()),
                       best_single_branch_correct=int(best)) for scene, good, ref, test, best in zip(
                VIEWS, any_branch, reference, candidate, hits[:, :3].sum(axis=2).max(axis=1), strict=True)}


def score(runtime, side):
    rt, project, root = runtime_spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Only the independent CPU scoring process may open source V truth')
    for other in GPUS:
        frozen_prediction(root, other, rt['code_commit'])
    ids, rx, days, decisions, chosen = frozen_prediction(root, side, rt['code_commit'], arrays=True)
    labels = source_truth(project, side, ids, rx)
    paired = summarize(decisions, labels, rx, days, READOUTS)
    proxy = summarize(decisions, decisions[0, 0], rx, days, READOUTS)['overall']
    counts = {view: {mode: np.bincount(selected, minlength=len(BRANCHES)).tolist()
                     for mode, selected in zip(MODES, choices, strict=True)}
              for view, choices in zip(VIEWS, chosen, strict=True)}
    write(root / side / 'source-scores.json', dict(
        status='SOURCE_V_SCORED', truth_last=True, target_reads=0, optimizer_steps=0,
        dataset=side, source_V_historically_exposed=True, parent=route.parent.RUN,
        frozen_readout='raw_protection', paired=paired, clean_direct_proxy=proxy,
        clean_direct_truth_correct=int((decisions[0, 0] == labels).sum()),
        branch_oracle=oracle(decisions, labels, side), branch_order=list(BRANCHES), route_counts=counts))


def dispatch(runtime):
    rt, _, root = runtime_spec(runtime)
    route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    state = root / 'state.json'
    atomic = route.joint.training.write_atomic
    for side in GPUS:
        frozen_prediction(root, side, rt['code_commit'])
    atomic(state, dict(status='SOURCE_V_PREDICTIONS_FROZEN', source_truth_reads=0, target_reads=0))
    try:
        for side in GPUS:
            with (root / side / 'score.log').open('x', encoding='utf-8') as log:
                subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime), side], check=True,
                               env=dict(os.environ, CUDA_VISIBLE_DEVICES=''), stdin=subprocess.DEVNULL,
                               stdout=log, stderr=subprocess.STDOUT)
        evidence = {side: read(root / side / 'source-scores.json') for side in GPUS}
        if any(row['status'] != 'SOURCE_V_SCORED' or not row['truth_last'] for row in evidence.values()):
            raise ValueError('Incomplete independent source V scoring')
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        atomic(state, dict(status='SOURCE_V_SCORING_FAILED', target_reads=0))
        raise
    atomic(state, dict(status='SOURCE_V_DIAGNOSTIC_SCORED', target_reads=0, optimizer_steps=0, truth_last=True))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest='action', required=True)
    for name in ('dispatch', 'worker', 'score'):
        command = commands.add_parser(name)
        command.add_argument('runtime', type=Path)
        if name != 'dispatch':
            command.add_argument('side', choices=tuple(GPUS))
    args = vars(parser.parse_args())
    {'dispatch': dispatch, 'worker': worker, 'score': score}[args.pop('action')](**args)

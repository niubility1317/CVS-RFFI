"""Freeze a small, predefined Practical stress check on historical weakest receivers."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import zipfile

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.evaluation import handle
from experiments.pamf_lora_main import shared_scratch_formal as existing
from experiments.pamf_lora_main import unified_paired_wave_source as source
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_engine import validate_native_iq
from experiments.pamf_r46_cuda_graph.graph import GraphCache
from experiments.pamf_restoration.models import complex_iq, pair


RUN = '20261202-phase1-unified-practical-priority-rx-s2026122161-r01'
MODULE = 'experiments.pamf_lora_main.unified_priority_rx'
TRAIN_COMMIT = '99ec4f41a7921696c9de48cd5087848c978a209b'
BASELINE = '20261202-phase1-unified-practical-half-merge-formal-s2026122071-r01'
GPUS = {'lora': 3, 'wisig': 7}
LORA_RECEIVERS = ('n210_2', 'n210_3', 'pluto_2', 'rtl_4')
WISIG_RECEIVERS = ('14-7', '8-8')
LORA_COUNT = 480
WISIG_COUNTS = {'cross_rx': 4200, 'cross_both': 1400}
CLASSES = {'lora': 10, 'wisig': 6}
BATCH = {'lora': 8, 'wisig': 32}
SEED = 2026122161
VIEWS = existing.formal.VIEWS
MODES = {'lora': ('real_gain', 'prior_half_merge', 'paired_wave'),
         'wisig': ('dura_v1', 'prior_half_merge', 'paired_wave')}
read, write = source.read, source.write


def spec(runtime):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN:
        raise ValueError('Expected registered immutable priority-receiver audit')
    return rt, project, root


def subset(total, size, offset):
    return np.sort(np.random.default_rng(SEED + offset).choice(total, size, replace=False))


def members(side):
    if side == 'lora':
        return {rx: (existing.formal.LORA_N, LORA_COUNT) for rx in LORA_RECEIVERS}
    return {split: (existing.formal.SPLITS[split], size) for split, size in WISIG_COUNTS.items()}


def positions(side, key):
    offset = tuple(members(side)).index(key) + (100 if side == 'wisig' else 0)
    return subset(*members(side)[key], offset)


def training_frozen(project):
    root = project / 'runs' / source.RUN
    state = read(root / 'state.json')
    if state['status'] != f'{source.STATUS}_SCORED' or not state['truth_last'] or state['target_reads']:
        raise ValueError('Finish the independent source experiment before any priority-receiver prediction')
    for side in GPUS:
        source.fit_proof(root, side, TRAIN_COMMIT)


class Predictor:
    def __init__(self, model, teacher, dataset):
        self.model, self.teacher = model, teacher
        self.dataset = dataset
        self.graph = GraphCache(self.waves, validator=validate_native_iq)

    def waves(self, native):
        raw = complex_iq(native) if self.dataset == 'wisig' else native
        frame, valid = self.model.prepare(raw)
        result = self.model.fusion(*frame)
        return frame.reference, result, valid & result.isfinite().all()

    def __call__(self, values):
        raw = existing.as_complex(values)
        native = pair(raw) if self.dataset == 'wisig' else raw
        reference, result, valid = self.graph(native)
        logits = self.teacher(torch.cat((reference, result)))
        if not bool(valid & logits.isfinite().all()) or logits.shape != (2 * len(raw), CLASSES[self.dataset]):
            raise FloatingPointError('Invalid frozen priority-receiver prediction')
        return tuple(np.asarray(x.cpu().tolist(), dtype=np.int16) for x in logits.argmax(1).chunk(2))


def controls(project, side, member, scene, rows, reference, candidate):
    base = project / 'runs' / BASELINE / side
    old = np.load(base / member / f'{scene}.npy', allow_pickle=False)[:, rows]
    existing.formal.validate_matrix({'view': old}, ('view',), count=len(rows), classes=CLASSES[side])
    local_control = 2 if side == 'lora' else 1
    bench = 2 if side == 'lora' else 3
    replay_differences = int(np.count_nonzero(reference != old[local_control]))
    return np.stack((old[bench], old[4], candidate)), replay_differences


def predict_rows(predict, values, size):
    parts = [predict(values[i:i+size]) for i in range(0, len(values), size)]
    return tuple(np.concatenate(items) for items in zip(*parts, strict=True))


def lora(rt, project, root, predict, smoke):
    from experiments.pamf_lora_main import w24_joint_pamf as parent
    from experiments.pamf_lora_main.lora_native_channel import channel_job
    target = project/'releases'/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
    parent.target_contract(target)
    old_imports = sys.path.copy()
    simulator = str(Path(rt['frozen_sources']['G'])/'code')
    try:
        sys.path[:] = [rt['release_root'], simulator, *old_imports]
        with ProcessPoolExecutor(max_workers=6, mp_context=multiprocessing.get_context('spawn')) as pool:
            serial = np.stack([parent.channel_job(VIEWS[-1], 'b200_1', item) for item in enumerate(smoke)])
            parallel = np.stack(list(pool.map(partial(channel_job, VIEWS[-1], 'b200_1'), enumerate(smoke))))
            if not np.array_equal(serial, parallel):
                raise ValueError('Registered LoRa channel and current subset renderer differ')
            for rx in LORA_RECEIVERS:
                rows = positions('lora', rx)
                raw = parent.native(target, rx, existing.formal.LORA_N)
                folder = root/'lora'/rx
                folder.mkdir()
                existing.formal.save_array(folder/'positions.npy', rows)
                for scene in VIEWS:
                    if scene == 'clean':
                        obs = raw[rows]
                    else:
                        jobs = zip(map(int, rows), raw[rows], strict=True)
                        obs = np.stack(list(pool.map(partial(channel_job, scene, rx), jobs, chunksize=16)))
                    reference, candidate = predict_rows(predict, obs, BATCH['lora'])
                    values, changes = controls(project, 'lora', rx, scene, rows, reference, candidate)
                    existing.formal.save_array(folder/f'{scene}.npy', values)
                    print('PRIORITY_RX_PREDICTED lora', rx, scene, len(rows), changes, flush=True)
    finally:
        sys.path[:] = old_imports


def wisig(project, root, predict):
    cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
               'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
    parent = project/'runs'/'20261123-phase1-wisig-r69-paired-main-m6-r01'/'full_views'
    for key, (count, _) in members('wisig').items():
        manifest, ids, cache_positions = handle(parent/key, cfg['classes'])
        old_ids = np.load(project/'runs'/BASELINE/'wisig'/key/'ids.npy', allow_pickle=False)
        if manifest['channel'] != 'full/post_sync/noeq' or len(ids) != count or not np.array_equal(old_ids, ids):
            raise ValueError('New WiSig prediction IDs differ from the frozen observation and control contract')
        rows = positions('wisig', key)
        selected = rows if cache_positions is None else cache_positions[rows]
        folder = root/'wisig'/key
        folder.mkdir()
        existing.formal.save_array(folder/'positions.npy', rows)
        existing.formal.save_array(folder/'ids.npy', ids[rows])
        for scene in VIEWS:
            path = Path(manifest['clean_ref']) if scene == 'clean' else Path(manifest['observations_root'])/f'{scene}.npy'
            obs = np.load(path, mmap_mode='r', allow_pickle=False)
            if obs.shape[1:] != (2, 256) or obs.dtype != np.float32:
                raise ValueError('WiSig observations must use registered native I/Q')
            reference, candidate = predict_rows(predict, obs[selected], BATCH['wisig'])
            values, changes = controls(project, 'wisig', key, scene, rows, reference, candidate)
            existing.formal.save_array(folder/f'{scene}.npy', values)
            print('PRIORITY_RX_PREDICTED wisig', key, scene, len(rows), changes, flush=True)


@torch.no_grad()
def worker(runtime, side):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != str(GPUS[side]):
        raise ValueError('Expected the registered priority receiver GPU')
    numerical_policy()
    training_frozen(project)
    if read(project/'runs'/BASELINE/'state.json')['status'] != 'ALL_FORMAL_PREDICTIONS_FROZEN':
        raise ValueError('The original formal comparison must be complete')
    handle_source, ids, _ = source.route.joint.window_screen.source_with_spawn_path(rt, side)
    teacher = source.route.joint.source_teacher(rt, side)
    candidate = source.load_candidate(project, side, 'cuda', code=TRAIN_COMMIT)
    predict = Predictor(candidate, teacher, side)
    packets = source.route.joint.source_io.packet_arrays(handle_source, np.asarray(ids[:2]), side)
    iq = existing.as_complex(packets)
    native = pair(iq) if side == 'wisig' else iq
    expected = candidate(native)
    _, actual, valid = predict.graph(native)
    torch.testing.assert_close(actual, complex_iq(expected) if side == 'wisig' else expected, rtol=0, atol=0)
    if not bool(valid) or predict(packets)[1].shape != (2,):
        raise ValueError('Expected real source-only priority-receiver checkpoint smoke')
    print('PRIORITY_RX_NATIVE_SMOKE', side, 'PASS', flush=True)
    if side == 'lora':
        lora(rt, project, root, predict, np.stack([existing.complex_packet(value, 8192) for value in packets]))
    else:
        wisig(project, root, predict)
    write(root/side/'predictions-frozen.json', dict(status='PRIORITY_RX_PREDICTIONS_FROZEN',
          dataset=side, members=list(members(side)), views=list(VIEWS), modes=list(MODES[side]),
          truth_read=False, source_run=source.RUN, source_commit=TRAIN_COMMIT, code_commit=rt['code_commit']))


def frozen(root, side, code=None):
    proof = read(root/side/'predictions-frozen.json')
    code = proof.get('code_commit') if code is None else code
    expected = dict(status='PRIORITY_RX_PREDICTIONS_FROZEN', dataset=side, members=list(members(side)),
                    views=list(VIEWS), modes=list(MODES[side]), truth_read=False, source_run=source.RUN,
                    source_commit=TRAIN_COMMIT, code_commit=code)
    if proof != expected:
        raise ValueError('Incomplete frozen priority-receiver rows')
    outputs = {}
    for key, (_, size) in members(side).items():
        folder = root/side/key
        rows = np.load(folder/'positions.npy', allow_pickle=False)
        if not np.array_equal(rows, positions(side, key)):
            raise ValueError('Changed deterministic target subset')
        predictions = {scene: np.load(folder/f'{scene}.npy', allow_pickle=False) for scene in VIEWS}
        for arr in predictions.values():
            if arr.shape != (len(MODES[side]), size) or arr.dtype != np.int16 or arr.min() < 0 or arr.max() >= CLASSES[side]:
                raise ValueError('Invalid priority test decision matrix')
        ids = np.load(folder/'ids.npy', allow_pickle=False) if side == 'wisig' else rows
        if ids.shape != (size,) or len(set(ids.tolist())) != size:
            raise ValueError('Priority target IDs are incomplete')
        outputs[key] = (ids, np.stack(tuple(predictions.values())))
    return code, outputs


def require_state(root):
    state = read(root/'state.json')
    if state.get('status') != 'PRIORITY_RX_BOTH_FROZEN' or state.get('target_truth_read') is not False:
        raise ValueError('Both priority target prediction subsets must freeze before reading truth')
    return state['code_commit']


def dispatch(runtime):
    rt, _, root = spec(runtime)
    source.route.joint.window_screen.run_workers(runtime, run=RUN, module=MODULE, gpus=GPUS)
    for side in GPUS:
        frozen(root, side, rt['code_commit'])
    source.route.joint.training.write_atomic(root/'state.json', dict(status='PRIORITY_RX_BOTH_FROZEN',
        code_commit=rt['code_commit'], target_truth_read=False))
    with (root/'wisig'/'score.log').open('x', encoding='utf-8') as log:
        subprocess.run([sys.executable, '-u', '-m', MODULE, 'score_wisig', str(runtime),
                        str(root/'wisig'/'scores.json')], check=True, stdin=subprocess.DEVNULL,
                       stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, CUDA_VISIBLE_DEVICES=''))


def score_lora(root, dataset, output):
    from experiments.pamf_lora_main.w24_native_full import TARGET
    from experiments.pamf_lora_main.data import label_ids, packet_indices, recording
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('LoRa priority truth requires the independent CPU scorer')
    code = require_state(root)
    _, values = frozen(root, 'lora', code)
    per_receiver = {}
    with tempfile.TemporaryDirectory(prefix='priority_lora_truth_') as scratch:
        with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
            for key, (rows, pred) in values.items():
                count = existing.formal.LORA_N
                with recording(archive, f'{key}_test.h5', Path(scratch)) as capture:
                    labels = label_ids(capture, count)[packet_indices(count, TARGET.index(key))][rows]
                per_receiver[key] = summarize(pred, labels, np.full(len(labels), key),
                    np.full(len(labels), 'date_unavailable'), MODES['lora'], draws=2000, seed=SEED)
    write(output, dict(dataset='lora', status='ANALYZED', truth_last=True, groups=per_receiver))


def score_wisig(runtime, output):
    rt, project, root = spec(runtime)
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('WiSig priority truth requires the independent CPU scorer')
    code = require_state(root)
    complete = {side:frozen(root, side, code) for side in GPUS}
    cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
               'score__main_split-repl-shuffled_time-3view-s2026092701.json')
    batches = []
    for key, (ids, predictions) in complete['wisig'][1].items():
        truth = read(Path(cfg['tests'][key]['truth']))
        meta = [truth[str(item)] for item in ids]
        batches.append((predictions, np.asarray([row['label'] for row in meta], dtype=np.int64),
                        np.asarray([str(row['receiver']) for row in meta]), np.asarray([str(row['day']) for row in meta])))
    predictions, labels, receivers, days = (np.concatenate(v, axis=axis) for v, axis in
                                            zip(zip(*batches, strict=True), (2, 0, 0, 0), strict=True))
    groups = {}
    for key in WISIG_RECEIVERS:
        mask = receivers == key
        groups[key] = summarize(predictions[:, :, mask], labels[mask], receivers[mask], days[mask],
                                MODES['wisig'], draws=2000, seed=SEED)
    write(output, dict(dataset='wisig', status='ANALYZED', truth_last=True, groups=groups,
                       blind_sample_count=len(labels)))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='operation', required=True)
    for name in ('dispatch', 'worker', 'score_wisig', 'score_lora'):
        action = sub.add_parser(name)
        if name == 'score_lora':
            for field in ('root', 'dataset', 'output'):
                action.add_argument(field, type=Path)
        else:
            action.add_argument('runtime', type=Path)
            if name == 'worker':
                action.add_argument('side', choices=tuple(GPUS))
            if name == 'score_wisig':
                action.add_argument('output', type=Path)
    args = vars(parser.parse_args())
    {'dispatch':dispatch, 'worker':worker, 'score_wisig':score_wisig,'score_lora':score_lora}[args.pop('operation')](**args)

"""Evaluate fixed IQ-only protection through exact, frozen source decisions."""

import argparse
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.pamf_lora_main import unified_coarse_fusion_source as parent
from experiments.pamf_lora_main import unified_source_fit_cache as cache
from experiments.pamf_lora_main.shared_formal_score_core import summarize
from experiments.pamf_lora_main.unified_native_iq_guard import (
    QUANTILES, RULES, correction_allowed, descriptors, quality_thresholds,
)
from experiments.pamf_restoration.models import pair


RUN = '20261201-phase1-unified-native-iq-guard-source-s2026120331-r02'
MODULE = 'experiments.pamf_lora_main.unified_native_iq_guard_source'
HARD_COMMIT = 'fae6d49d1746ec00c100d29ff262dc899d10ac87'
CACHE_COMMIT = '4b923fdfeb801a41d11ad18d9bd98896d0be4669'
MODES = ('full', 'unprotected', *RULES)
FEATURES = ('coherence', 'block_peak_to_mean', 'spectral_flatness')
VIEWS, COUNT = parent.VIEWS, parent.COUNT
read, write = parent.read, parent.write


def runtime_spec(path):
    rt = read(path)
    project, root = Path(rt['project']), Path(rt['run_root'])
    if rt['run_id'] != RUN or root != project / 'runs' / RUN or os.environ.get('CUDA_VISIBLE_DEVICES') != '':
        raise ValueError('Expected the registered CPU-only immutable source guard')
    torch.set_num_threads(2)
    return rt, project, root


@torch.no_grad()
def fit_thresholds(rt, project, side):
    folder = project / 'runs' / cache.RUN / side
    proof = read(folder / 'cache.json')
    expected = dict(status='CACHE_READY', dataset=side, source_role='U_s', packets=cache.FIT_COUNT,
                    exact_readback=True, source_tx_reads=0, source_v_reads=0, target_reads=0,
                    code_commit=CACHE_COMMIT)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected the verified source-U observation cache')
    data = torch.load(folder / 'fit.pt', weights_only=True, map_location='cpu')
    if data['contract'] != cache.source_contract(rt, side):
        raise ValueError('Incorrect native source-U observation contract')
    iq = data['received']
    if iq.shape != (cache.FIT_COUNT, cache.PACKET_SIZE[side]) or iq.dtype != torch.complex64:
        raise ValueError('Incorrect native source-U IQ')
    features = torch.cat([descriptors(pair(x) if side == 'wisig' else x) for x in iq.split(64)])
    if not bool(features.isfinite().all()):
        raise FloatingPointError('Invalid source-U quality features')
    return quality_thresholds(features)


def same_rows(first, second):
    return all(np.array_equal(x, y) for x, y in zip(first[:3], second[:3], strict=True))


def source_observations(project, side, hard):
    if side == 'lora':
        root = project / 'runs' / parent.RUN
        manifest = read(root / side / 'predictions-frozen.json')
        saved = parent.frozen(root, side, parent.COARSE_COMMIT)
        if not manifest['cached_native_observations'] or not same_rows(saved, hard):
            raise ValueError('LoRa guard inputs differ from the frozen predictions')
        return root / side / 'source-observations'
    _, source = parent.stage.validation.wisig_config(project)
    meta = tuple(parent.stage.validation.load_array(source, k) for k in ('physical_ids', 'rx', 'day'))
    if not same_rows(meta, hard) or not np.all(parent.stage.validation.load_array(source, 'roles') == 'V'):
        raise ValueError('WiSig guard inputs differ from the frozen predictions')
    return source


def native_tensor(values):
    if values.dtype == np.complex64:
        dtype = torch.complex64
    elif values.dtype == np.float32:
        dtype = torch.float32
    else:
        raise ValueError('Expected native complex64 or float32 IQ from the source cache')
    # Keep the exact native bytes across the archived NumPy/PyTorch boundary.
    buffer = bytearray(values.tobytes(order='C'))
    return torch.frombuffer(buffer, dtype=dtype).reshape(values.shape)


@torch.no_grad()
def predict(rt, project, root, side, hard):
    started = time.monotonic()
    thresholds = fit_thresholds(rt, project, side)
    source = source_observations(project, side, hard)
    ids, rx, days, baseline = hard
    fixed, learned = baseline[:, 0], baseline[:, 1]
    folder = root / side
    folder.mkdir()
    write(folder / 'thresholds.json', dict(dataset=side, source_role='U_s', source_cache=cache.RUN,
          source_packets=cache.FIT_COUNT, source_truth_reads=0, target_reads=0,
          feature_order=list(FEATURES), quantiles=list(QUANTILES), values=thresholds.tolist()))
    flags = []
    for view in VIEWS:
        values = parent.stage.validation.load_array(source, view)
        features = torch.cat([descriptors(native_tensor(values[i:i+64]))
                              for i in range(0, len(values), 64)])
        if len(features) != len(ids) or not bool(features.isfinite().all()):
            raise ValueError('Invalid native same-packet guard features')
        flags.append(np.asarray(correction_allowed(features, thresholds).tolist(), dtype=bool))
    mask = np.stack(flags)
    decisions = np.concatenate((baseline, np.where(mask, learned[:, None], fixed[:, None])), axis=1)
    with (folder / 'source-predictions.npz').open('xb') as stream:
        np.savez(stream, ids=ids, rx=rx, days=days, decisions=decisions, mask=mask)
    write(folder / 'predictions-frozen.json', dict(status='SOURCE_IQ_GUARD_PREDICTIONS_FROZEN',
          dataset=side, source_role='V', count=len(ids), modes=list(MODES), views=list(VIEWS),
          parent=parent.HARD_RUN, code_commit=rt['code_commit'], source_truth_reads=0, target_reads=0,
          optimizer_steps=0, elapsed_seconds=time.monotonic()-started))
    print('SOURCE_IQ_GUARD_FROZEN', side, len(ids), flush=True)


def frozen(root, side, code):
    folder = root / side
    proof = read(folder / 'predictions-frozen.json')
    expected = dict(status='SOURCE_IQ_GUARD_PREDICTIONS_FROZEN', dataset=side, source_role='V',
                    count=COUNT[side], modes=list(MODES), views=list(VIEWS), parent=parent.HARD_RUN,
                    code_commit=code, source_truth_reads=0, target_reads=0, optimizer_steps=0)
    if any(proof.get(key) != value for key, value in expected.items()):
        raise ValueError('Expected both complete truth-blind source protection matrices')
    with np.load(folder / 'source-predictions.npz', allow_pickle=False) as data:
        ids, rx, days, decisions, mask = (data[k] for k in ('ids', 'rx', 'days', 'decisions', 'mask'))
    shape = (len(VIEWS), len(MODES), COUNT[side])
    count = shape[-1]
    if (not parent.stage.validation.valid_ids(ids, count) or rx.shape != ids.shape or days.shape != ids.shape
            or decisions.shape != shape or decisions.dtype.kind != 'i'
            or mask.shape != (shape[0], len(RULES), count) or mask.dtype != np.bool_
            or decisions.min() < 0 or decisions.max() >= parent.stage.validation.CLASSES_PER_SIDE[side]
            or not np.array_equal(decisions[:, 2:], np.where(mask, decisions[:, 1:2], decisions[:, :1]))):
        raise ValueError('Invalid frozen source protection predictions')
    return ids, rx, days, decisions, mask


def score(runtime):
    rt, project, root = runtime_spec(runtime)
    if read(root / 'state.json')['status'] != 'SOURCE_IQ_GUARD_PREDICTIONS_FROZEN':
        raise ValueError('All source decisions must freeze before the independent truth process')
    complete = {side: frozen(root, side, rt['code_commit']) for side in COUNT}
    for side, (ids, rx, days, predictions, mask) in complete.items():
        truth = parent.stage.validation.source_truth(project, side, ids, rx)
        reports = {}
        for index, name in enumerate(MODES[1:], 1):
            paired = summarize(predictions[:, [0, index]], truth, rx, days, ('full', name),
                               draws=2000, seed=parent.SEED)
            reports[name] = dict(qualifies=parent.stage.qualifies(paired), scores=paired)
            if index >= 2:
                reports[name]['applied_by_view'] = mask[:, index-2].sum(1).tolist()
        fixed_ok = predictions[:, 0] == truth[None]
        learned_ok = predictions[:, 1] == truth[None]
        repairs = learned_ok & ~fixed_ok
        harms = fixed_ok & ~learned_ok
        write(root / side / 'source-scores.json', dict(status='SOURCE_IQ_GUARD_SCORED', dataset=side,
              truth_last=True, target_reads=0, modes=reports,
              oracle_repairs_by_view=repairs.sum(1).tolist(), unprotected_harms_by_view=harms.sum(1).tolist()))


def dispatch(runtime):
    rt, project, root = runtime_spec(runtime)
    original = project / 'runs' / parent.HARD_RUN
    if read(original / 'state.json')['status'] != 'SOURCE_COARSE_SCORED':
        raise ValueError('Expected current hard-pair source predictions to be complete')
    decisions = {side: parent.frozen(original, side, HARD_COMMIT) for side in COUNT}
    root.mkdir(exist_ok=False)
    atomic = parent.stage.validation.route.joint.training.write_atomic
    try:
        atomic(root / 'state.json', dict(status='RUNNING', target_reads=0, optimizer_steps=0))
        for side, hard in decisions.items():
            predict(rt, project, root, side, hard)
        for side in COUNT:
            frozen(root, side, rt['code_commit'])
        atomic(root / 'state.json', dict(status='SOURCE_IQ_GUARD_PREDICTIONS_FROZEN', target_reads=0,
                                        optimizer_steps=0))
        with (root / 'score.log').open('x', encoding='utf-8') as log:
            subprocess.run([sys.executable, '-u', '-m', MODULE, 'score', str(runtime)],
                           check=True, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        results = {side: read(root / side / 'source-scores.json') for side in COUNT}
        if any(r['status'] != 'SOURCE_IQ_GUARD_SCORED' or not r['truth_last'] for r in results.values()):
            raise ValueError('Incomplete independent source protection scores')
    except (OSError, TypeError, ValueError, FloatingPointError, RuntimeError, subprocess.SubprocessError):
        atomic(root / 'state.json', dict(status='FAILED', target_reads=0, optimizer_steps=0))
        raise
    eligible = [rule for rule in RULES if all(row['modes'][rule]['qualifies'] for row in results.values())]
    best = max(eligible, key=lambda rule: min(
        row['modes'][rule]['scores']['overall']['paired']['full']['six_scene']['difference_pp']
        for row in results.values()), default=None)
    atomic(root / 'state.json', dict(status='SOURCE_IQ_GUARD_SCORED', truth_last=True, target_reads=0,
                                    optimizer_steps=0, common_candidate=best, eligible=eligible))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=('dispatch', 'score'))
    parser.add_argument('runtime', type=Path)
    args = parser.parse_args()
    {'dispatch': dispatch, 'score': score}[args.action](args.runtime)

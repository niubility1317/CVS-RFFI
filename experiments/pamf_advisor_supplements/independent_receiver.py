"""Frozen PAMF, STAR and DURA comparison on the held-out Full WiSig receiver."""
import argparse
import csv
import json
import os
from pathlib import Path
import pickle
import subprocess
import time
import zipfile

import numpy as np

from . import full_cohort as base

RUN = '20261205-phase1-pamf-star-heldrx24-12-s2026092701-r02'
MODULE = 'experiments.pamf_advisor_supplements.independent_receiver'
RECEIVER = '24-12'
SOURCE_RECEIVERS = ('1-19', '18-2', '19-2', '2-19', '3-19')
CLASSES = ('14-10', '14-7', '20-15', '20-19', '6-15', '8-20')
SEED = 2026092701
DATA_SEED = 2026120501
CHANNEL_SEED = 2026120502
VIEWS = base.VIEWS
ROUTES = ('PAMF', 'STAR', 'PAMF_DURA')
MEMBERS = {
    '2021_03_08': ('pkl_wifi_eq_2021_03_08-20261028T143859Z-1-002.zip', (5, 1245, 1623, 1376, 1162, 1371)),
    '2021_03_15': ('pkl_wifi_eq_2021_03_15-20261028T144306Z-1-002.zip', (7, 1318, 1567, 1319, 1169, 1381)),
    '2021_03_23': ('pkl_wifi_eq_2021_03_23-20261028T144307Z-1-004.zip', (9, 1344, 1531, 1335, 1099, 1355)),
}
TOTAL = sum(sum(counts) for _, counts in MEMBERS.values())
STAR_RUN = '20261125-phase1-star-pamf-main-practical-m3-r01'
STAR_ROW = 'main-star-s2026092701'


def write_json(path, value):
    base._write(path, value)


def check_source_contract(contract, target_receiver=RECEIVER):
    if (contract.get('classes') != list(CLASSES) or contract.get('source_rxs') != [1, 3, 4, 6, 8]
            or target_receiver in SOURCE_RECEIVERS):
        raise ValueError('The fixed six-class F0 source contract and held-out receiver are required')


def reject_predictor_truth(config):
    base.reject_truth(config)
    if {'truth_path', 'truth_root', 'target_truth_path'} & set(config):
        raise ValueError('Predictor configuration contains truth')


class NumpyOnly(pickle.Unpickler):
    def find_class(self, module, name):
        try:
            from numpy._core.multiarray import _reconstruct
        except ImportError:
            from numpy.core.multiarray import _reconstruct
        allowed = {('numpy', 'ndarray'): np.ndarray, ('numpy', 'dtype'): np.dtype,
                   ('numpy.core.multiarray', '_reconstruct'): _reconstruct,
                   ('numpy._core.multiarray', '_reconstruct'): _reconstruct}
        if (module, name) not in allowed:
            raise pickle.UnpicklingError('Unexpected object in Full WiSig member')
        return allowed[module, name]


def normalize_packets(raw):
    if not isinstance(raw, np.ndarray) or raw.dtype != np.float64 or raw.ndim != 3 or raw.shape[1:] != (256, 2):
        raise ValueError('Expected Full WiSig float64[N,256,2]')
    x = np.asarray(raw, dtype=np.float32).transpose(0, 2, 1).copy()
    power = np.mean(x[:, 0] * x[:, 0] + x[:, 1] * x[:, 1], axis=1)
    if not np.isfinite(x).all() or not np.isfinite(power).all() or np.any(power <= 0):
        raise ValueError('Invalid raw IQ')
    return x / np.sqrt(power[:, None, None] + np.float32(1e-12))


def build(c):
    root = Path(c['data_root'])
    root.mkdir(parents=True, exist_ok=False)
    public, private = root / 'public', root / 'truth'
    public.mkdir(); private.mkdir()
    waveforms, labels, days, indices = [], [], [], []
    for day_index, (day, (archive, expected)) in enumerate(MEMBERS.items(), 1):
        member = f'pkl_wifi_eq_{day}/dataset_{day}_node{RECEIVER}.pkl'
        with zipfile.ZipFile(Path(c['full_data_root']) / archive) as package:
            with package.open(member) as stream:
                payload = NumpyOnly(stream).load()
        if not isinstance(payload, dict) or set(payload) != {'data', 'node_list'}:
            raise ValueError('Unexpected Full WiSig member format')
        names, arrays = payload['node_list'], payload['data']
        if not isinstance(names, list) or not isinstance(arrays, list) or len(names) != len(arrays) or len(set(names)) != len(names):
            raise ValueError('Invalid transmitter-to-array mapping')
        for label, (tx, count) in enumerate(zip(CLASSES, expected)):
            if tx not in names:
                raise ValueError('Missing registered transmitter')
            raw = arrays[names.index(tx)]
            if len(raw) != count:
                raise ValueError('Full source member differs from validated per-day metadata')
            waveforms.append(normalize_packets(raw))
            labels.extend([label] * count); days.extend([day_index] * count); indices.extend(range(count))
        print('HELDOUT_MEMBER_READY', day, sum(expected), flush=True)
    x = np.concatenate(waveforms)
    y, day, index = (np.asarray(v, dtype=np.int64) for v in (labels, days, indices))
    if x.shape != (TOTAL, 2, 256) or len(y) != TOTAL:
        raise ValueError('Invalid held-out population')
    order = np.random.default_rng(DATA_SEED).permutation(TOTAL)
    x, y, day, index = x[order], y[order], day[order], index[order]
    ids = np.arange(TOTAL, dtype=np.int64)
    np.save(public / 'iq.npy', x, allow_pickle=False)
    np.save(public / 'ids.npy', ids, allow_pickle=False)
    np.savez(private / 'truth.npz', ids=ids, y=y, day=day, within_tx_index=index)
    write_json(public / 'manifest.json', dict(schema='phase1_heldout_rx_v1', data_status='VALIDATED_ONCE',
        capsule_id=f'{RUN}-public', split_id=f'{RECEIVER}-D1-D3-fixed', receiver=RECEIVER,
        count=TOTAL, physical_id='receiver/TX/date/eq/original_index', ordering='fixed label-blind shuffle',
        preprocessing='equalized1; FP32; 256 points; one per-record unit RMS'))
    write_json(root / 'complete.json', dict(status='HELDOUT_DATA_READY', count=TOTAL,
        source_receivers_disjoint=True, data_status='VALIDATED_ONCE'))
    print('HELDOUT_DATA_READY', TOTAL, flush=True)


def star_logits(model, x, view):
    import torch
    import torch.nn.functional as F
    from experiments.star_pamf_practical.view_bn import encode_view
    z = torch.complex(x[:, 0], x[:, 1])
    padded = F.pad(z, (0, 256))
    spectrum = torch.fft.fft(padded, dim=-1, norm='ortho')
    missing = torch.zeros_like(padded)
    encoded = torch.cat((padded, missing, spectrum, missing), dim=-1)
    features = encode_view(model.encoder, torch.stack((encoded.real, encoded.imag), dim=1),
                           'clean' if view == 'clean' else 'sg')
    result = model.classifier(features[:, 128:], stochastic=False)
    if result.shape != (len(x), len(CLASSES)) or not bool(torch.isfinite(result).all()):
        raise FloatingPointError('Invalid STAR logits')
    return result


def freeze_star(model, state):
    model.load_state_dict(state, strict=True)
    model.eval().requires_grad_(False)
    return model


def models(c):
    reject_predictor_truth(c)
    import torch
    from experiments.pamf_paper_completion.runner import activate
    activate(c)
    from experiments.cric_dura_comparison.frozen_inference import load_G
    from experiments.pamf_paper_completion.model import load_reader
    from experiments.star_pamf_practical.model import Ni_model_2part
    contract = base._read(c['source_contract'])
    check_source_contract(contract)
    reader, _ = load_reader(c['source_output'], contract, c['paper_row'], 'cuda:0')
    restorer = load_G(c['g'], contract, 'cuda:0')
    star_dir = Path(c['star_source'])
    complete = base._read(star_dir / 'complete.json')
    resolved = base._read(star_dir / 'resolved_config.json')
    if (complete.get('status') != 'SOURCE_TRAINED_FROZEN' or complete.get('target_access') is not False
            or complete.get('U_TX_truth_read') is not False or complete.get('model_seed') != SEED
            or complete.get('epoch') != 100 or resolved.get('checkpoint_init') != 'scratch'
            or Path(resolved['source_cache']) != Path(c['source_contract']).parent):
        raise ValueError('STAR checkpoint source contract or training provenance differs')
    checkpoint = torch.load(complete['checkpoint'], map_location='cuda:0', weights_only=True)
    if (checkpoint['run_id'], checkpoint['row_id'], checkpoint['model_seed'], checkpoint['epoch']) != (STAR_RUN, STAR_ROW, SEED, 100):
        raise ValueError('Unexpected frozen STAR checkpoint identity')
    star = freeze_star(Ni_model_2part(len(CLASSES)).to('cuda:0'), checkpoint['state_dict'])
    return reader, restorer, star


def smoke(c):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_stage2_inference.engine import InferenceEngine
    reader, restorer, star = models(c)
    x = tensor(np.asarray(np.load(c['source_smoke'], mmap_mode='r', allow_pickle=False)[:4], dtype=np.float32), 'cuda:0')
    with torch.inference_mode():
        restored = InferenceEngine(restorer, reuse=True, graph=True, native=False)(x)[0]
        base.logits(reader, x); base.logits(reader, restored)
        star_logits(star, x, 'clean'); star_logits(star, x, 'practical_high')
    write_json(c['smoke_output'], dict(status='PASS', source_count=len(x), target_reads=0,
                                       models=['PAMF', 'STAR', 'DURA']))
    print('HELDOUT_REAL_CHECKPOINT_NO_QUERY_SMOKE_PASS', flush=True)


def predict(c):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_stage2_inference.engine import InferenceEngine
    from experiments.pamf_channel_pl.restored_source import snapshot, unchanged
    from . import dura
    reject_predictor_truth(c)
    public = Path(c['public_data'])
    manifest = base._read(public / 'manifest.json')
    if (manifest['schema'], manifest['data_status'], manifest['receiver'], manifest['count']) != (
            'phase1_heldout_rx_v1', 'VALIDATED_ONCE', RECEIVER, TOTAL):
        raise ValueError('Held-out data contract differs')
    ids = np.load(public / 'ids.npy', allow_pickle=False)
    clean = np.load(public / 'iq.npy', mmap_mode='r', allow_pickle=False)
    if ids.shape != (TOTAL,) or len(np.unique(ids)) != TOTAL or clean.shape != (TOTAL, 2, 256) or clean.dtype != np.float32:
        raise ValueError('Invalid public held-out data')
    reader, restorer, star = models(c)
    before = [snapshot(model) for model in (reader, restorer, star)]
    engine = InferenceEngine(restorer, reuse=True, graph=True, native=False)
    dura.SEED = CHANNEL_SEED
    root = Path(c['output_root']); root.mkdir(parents=True, exist_ok=False)
    values = {}
    for view in VIEWS:
        received = np.asarray(clean) if view == 'clean' else dura.simulated(clean, ids, 'fresh_' + view)
        decisions = {route: [] for route in ROUTES}
        with torch.inference_mode():
            for start in range(0, TOTAL, 128):
                x = tensor(np.ascontiguousarray(received[start:start + 128], dtype=np.float32), 'cuda:0')
                restored = engine(x)[0]
                for route, output in (('PAMF', base.logits(reader, x)), ('STAR', star_logits(star, x, view)),
                                      ('PAMF_DURA', base.logits(reader, restored))):
                    decisions[route].extend(output.argmax(1).cpu().tolist())
        for route in ROUTES:
            values[route + '__' + view] = np.asarray(decisions[route], dtype=np.int64)
        print('HELDOUT_PREDICTED', view, TOTAL, flush=True)
    if any(not unchanged(model, state) for model, state in zip((reader, restorer, star), before)):
        raise ValueError('Frozen model state changed')
    np.savez(root / 'predictions.npz', ids=ids, **values)
    write_json(root / 'complete.json', dict(status='ALL_PREDICTIONS_COMPLETE', count=TOTAL,
        routes=list(ROUTES), views=list(VIEWS), truth_read=False, query_fit=False))


def validate_predictions(root):
    complete = base._read(root / 'complete.json')
    if complete != dict(status='ALL_PREDICTIONS_COMPLETE', count=TOTAL, routes=list(ROUTES),
                        views=list(VIEWS), truth_read=False, query_fit=False):
        raise ValueError('All declared predictions must finish before truth is opened')
    with np.load(root / 'predictions.npz', allow_pickle=False) as archive:
        if set(archive.files) != {'ids'} | {route + '__' + view for route in ROUTES for view in VIEWS}:
            raise ValueError('Incomplete predictions')
        values = {key: archive[key].copy() for key in archive.files}
    if values['ids'].shape != (TOTAL,) or len(np.unique(values['ids'])) != TOTAL:
        raise ValueError('Invalid predicted IDs')
    for key, value in values.items():
        if key != 'ids' and (value.shape != (TOTAL,) or value.dtype.kind not in 'iu' or np.any(value < 0) or np.any(value >= len(CLASSES))):
            raise ValueError('Invalid predicted labels')
    return values


def score(c):
    from experiments.cric_dura_comparison.evaluation import metrics
    values = validate_predictions(Path(c['prediction_output']))
    with np.load(c['truth_path'], allow_pickle=False) as truth:
        ids, labels, days = truth['ids'], truth['y'], truth['day']
        if not np.array_equal(ids, values['ids']) or labels.shape != (TOTAL,) or days.shape != (TOTAL,):
            raise ValueError('Truth and predicted physical IDs differ')
    strata = [('overall', 'ALL', np.ones(TOTAL, dtype=bool))]
    strata += [('transmitter', tx, labels == i) for i, tx in enumerate(CLASSES)]
    strata += [('day', day, days == i) for i, day in enumerate(MEMBERS, 1)]
    strata += [('transmitter_day', tx + '/' + day, (labels == i) & (days == j))
               for i, tx in enumerate(CLASSES) for j, day in enumerate(MEMBERS, 1)]
    rows = []
    for view in VIEWS:
        ref = values['PAMF__' + view]
        for route in ROUTES:
            pred = values[route + '__' + view]
            for dimension, stratum, mask in strata:
                result = metrics(labels[mask], pred[mask], len(CLASSES))
                result.pop('confusion', None)
                present = np.unique(labels[mask])
                result['macro_accuracy'] = float(np.mean([
                    np.mean(pred[mask][labels[mask] == label] == label) for label in present
                ]))
                good_ref, good_new = ref[mask] == labels[mask], pred[mask] == labels[mask]
                rows.append(dict(view=view, route=route, dimension=dimension, stratum=stratum,
                    repairs=int((~good_ref & good_new).sum()), damage=int((good_ref & ~good_new).sum()), **result))
    root = Path(c['output_root']); root.mkdir(parents=True, exist_ok=False)
    with (root / 'scores.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    summary = []
    for route in ROUTES:
        overall = [r for r in rows if r['dimension'] == 'overall' and r['route'] == route]
        for row in overall:
            summary.append({key: row[key] for key in ('route', 'view', 'count', 'accuracy', 'macro_accuracy', 'macro_f1', 'repairs', 'damage')})
        practical = [r for r in overall if r['view'] != 'clean']
        if len(practical) != 6:
            raise ValueError('Incomplete practical score summary')
        summary.append(dict(route=route, view='six_practical_mean', count=TOTAL,
            accuracy=float(np.mean([r['accuracy'] for r in practical])),
            macro_accuracy=float(np.mean([r['macro_accuracy'] for r in practical])),
            macro_f1=float(np.mean([r['macro_f1'] for r in practical]))))
    write_json(root / 'summary.json', dict(status='ANALYZED', receiver=RECEIVER, model_seed=SEED,
        class_counts={tx: int(np.sum(labels == i)) for i, tx in enumerate(CLASSES)},
        rows=summary, truth_last=True, target_feedback_forbidden=True))
    write_json(root / 'complete.json', dict(status='SCORED_COMPLETE', truth_last=True, rows=len(rows)))
    print('HELDOUT_SCORED', len(rows), flush=True)


def eligible_gpus(gpus, processes, choices, min_free):
    ready = []
    for index, uuid, free in gpus:
        occupied = {pid for process_uuid, pid in processes if process_uuid == uuid}
        if index in choices and free >= min_free and len(occupied) < 4:
            ready.append(index)
    return [index for index in choices if index in ready]


def available(rt):
    from experiments.pamf_repl_completion.runner import processes as pending_workers
    output = subprocess.check_output(['nvidia-smi', '--query-gpu=index,uuid,memory.free', '--format=csv,noheader,nounits'], text=True)
    gpus = [(int(a), b.strip(), int(c)) for a, b, c in (line.split(',') for line in output.splitlines())]
    output = subprocess.check_output(['nvidia-smi', '--query-compute-apps=gpu_uuid,pid', '--format=csv,noheader,nounits'], text=True)
    processes = [(a.strip(), int(b)) for a, b in (line.split(',') for line in output.splitlines())]
    uuids = {index: uuid for index, uuid, _ in gpus}
    processes.extend((uuids[gpu], pid) for pid, gpu in pending_workers().items() if gpu in uuids)
    return eligible_gpus(gpus, processes, rt['allowed_gpus'], rt['min_free_mib'])


def config_path(root, action):
    return Path(root) / ('smoke-config.json' if action == 'smoke' else action + '.json')


def dispatch(rt):
    root = Path(rt['run_root']); root.mkdir(parents=True, exist_ok=False); (root / 'logs').mkdir()
    context = base._read(rt['context']); h = context['handles']['F0']
    old = base._read(Path(rt['project']) / 'runs' / base.PAPER / 'sources.json')[base.original_row(SEED)]
    if old['row']['model_seed'] != SEED or old['row']['method'] != 'ssl' or not old['row']['permuted']:
        raise ValueError('Unexpected PAMF source row')
    g = context['caches']['F0']['LU']['G']
    if g['kind'] != 'original_F0_LU' or g['roles'] != 'LU':
        raise ValueError('Unexpected F0 restorer')
    data_root = root / 'data'
    common = dict(source_contract=h['source_contract'], source_output=old['source_output'], paper_row=old['row'],
        source_smoke=str(Path(h['source_cache']) / 'L_s_x.npy'), frozen_sources=context['runtime']['frozen_sources'], g=g,
        star_source=str(Path(rt['project']) / 'runs' / STAR_RUN / 'F' / STAR_ROW / 'source'),
        smoke_output=str(root / 'smoke.json'))
    reject_predictor_truth(common)
    configs = {
        'smoke': common,
        'build': dict(full_data_root=rt['full_data_root'], data_root=str(data_root)),
        'predict': dict(common, public_data=str(data_root / 'public'), output_root=str(root / 'predictions')),
        'score': dict(prediction_output=str(root / 'predictions'), truth_path=str(data_root / 'truth' / 'truth.npz'),
                      output_root=str(root / 'scores')),
    }
    for action, config in configs.items():
        write_json(config_path(root, action), config)
    state = dict(status='WAITING_FOR_SMOKE_GPU', pid=os.getpid(), code_commit=rt['code_commit'], jobs={})
    write_json(root / 'pipeline_state.json', state)
    def launch(action, gpu):
        cmd = [rt['python'], '-u', '-m', MODULE, action, '--config', str(config_path(root, action))]
        env = dict(os.environ, PYTHONPATH=rt['release_root'], CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                   OMP_NUM_THREADS='2', MKL_NUM_THREADS='2', OPENBLAS_NUM_THREADS='2')
        log = root / 'logs' / (action + '.log')
        with log.open('x') as stream:
            child = subprocess.Popen(cmd, cwd=rt['release_root'], env=env, stdin=subprocess.DEVNULL,
                                     stdout=stream, stderr=subprocess.STDOUT, start_new_session=True)
        item = dict(status='RUNNING', pid=child.pid, gpu=gpu, cwd=rt['release_root'], argv=cmd, log=str(log))
        state['jobs'][action] = item; state['status'] = action.upper() + '_RUNNING'
        write_json(root / 'pipeline_state.json', state)
        code = child.wait()
        item.update(status='COMPLETE' if code == 0 else 'FAILED', exit_code=code)
        write_json(root / 'pipeline_state.json', state)
        if code:
            state['status'] = 'FAILED_' + action.upper(); write_json(root / 'pipeline_state.json', state)
            raise RuntimeError(action + ' failed; partial output preserved')
    def wait_gpu():
        while True:
            ready = available(rt)
            if ready: return ready[0]
            time.sleep(15)
    launch('smoke', wait_gpu())
    if base._read(root / 'smoke.json')['status'] != 'PASS':
        raise ValueError('Real checkpoint smoke did not pass')
    launch('build', None)
    state['status'] = 'WAITING_FOR_PREDICT_GPU'; write_json(root / 'pipeline_state.json', state)
    launch('predict', wait_gpu())
    launch('score', None)
    if base._read(root / 'scores' / 'complete.json')['status'] != 'SCORED_COMPLETE':
        raise ValueError('Independent scoring incomplete')
    state['status'] = 'ANALYZED'; write_json(root / 'pipeline_state.json', state)
    print('HELDOUT_COMPARISON_ANALYZED', flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('action', choices=('dispatch', 'smoke', 'build', 'predict', 'score'))
    parser.add_argument('--config', required=True)
    args = parser.parse_args()
    globals()[args.action](base._read(args.config))

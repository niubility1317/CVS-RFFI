"""Local truth-last scoring of complete LoRa direct prediction rows."""
from pathlib import Path, PurePosixPath
from statistics import mean, stdev
import json
import subprocess
import sys
import time
import zipfile

import numpy as np

from .data import TARGET, CLASSES, VIEWS, recording, label_ids, packet_indices
from .five_direct import LIMIT, OLD, METHODS, RUN, SEEDS, read, row_name, write
from .ra_author_pl_delivery import receive_row, _ssh_program, _quiet_child_options
from .scoring import macro_f1

PAMF = '20261125-phase1-lora-w24-formal-both-routes-m3-r01'


def checked(x):
    if x.shape != (LIMIT,) or x.dtype.kind not in 'iu' or x.min()<0 or x.max()>=len(CLASSES):
        raise ValueError('Invalid TX prediction vector')
    return x.astype(np.int64)


def matrix(folder, method, seed):
    if read(folder/'complete.json') != dict(status='PREDICTIONS_FROZEN', seed=seed, method=method,
            views=list(VIEWS), receivers=list(TARGET), per_receiver=LIMIT, target_truth_read=False,
            reused_clean=seed==OLD):
        raise ValueError('Wrong row or incomplete test matrix')
    return np.stack([np.stack([checked(np.load(folder/f'{rx}__{v}__direct.npy', allow_pickle=False))
                               for rx in TARGET]) for v in VIEWS])


def pamf_matrix(base, seed):
    pieces = []
    for i in range(3):
        folder = base / PAMF / 'readout/predictions' / f'full_native-{i}'
        c = read(folder/'complete.json')
        if (c['status'] != 'PREDICTIONS_FROZEN' or c['processing_route'] != 'full_native'
                or c['seeds'] != list(SEEDS) or c['views'] != list(VIEWS) or c['modes'][0] != 'direct'
                or c['receivers'] != list(TARGET[i*5:i*5+5]) or c['target_truth_read']):
            raise ValueError('Mismatched PAMF direct readout')
        for rx in c['receivers']:
            with np.load(folder / f'{rx}.npz', allow_pickle=False) as z:
                pieces.append(np.stack([checked(z[v][SEEDS.index(seed), 0]) for v in VIEWS]))
    return np.stack(pieces, axis=1)


def score(pred, dataset, output, method, seed):
    if pred.shape != (7, len(TARGET), LIMIT):
        raise ValueError('All seven views must be frozen before truth')
    labels = []
    with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
        for i, rx in enumerate(TARGET):
            with recording(archive, f'{rx}_test.h5', output) as h:
                labels.append(label_ids(h, LIMIT)[packet_indices(LIMIT, i)])
    y = np.stack(labels).astype(np.int64)
    by_scene = {}
    for view, p in zip(VIEWS, pred, strict=True):
        ok = p == y
        by_scene[view] = dict(n=y.size, correct=int(ok.sum()), accuracy=float(ok.mean()),
            macro_f1=macro_f1(y.ravel(), p.ravel()),
            by_rx={r: float(v) for r, v in zip(TARGET, ok.mean(axis=1))},
            by_tx={str(tx):float(ok[y==i].mean()) for i, tx in enumerate(CLASSES)})
    return dict(run_id=RUN, method=method, seed=seed, truth_last=True, views=by_scene,
                clean=by_scene['clean']['accuracy'], clean_f1=by_scene['clean']['macro_f1'],
                six=mean(by_scene[v]['accuracy'] for v in VIEWS[1:]),
                six_f1=mean(by_scene[v]['macro_f1'] for v in VIEWS[1:]))


def summary(output):
    rows = {}
    for method in (*METHODS, 'pamf'):
        group = [read(output / f'scores-{row_name(method,s)}.json') for s in SEEDS]
        rows[method] = {key: [mean(vals), stdev(vals)] for key in ('clean','clean_f1','six','six_f1')
                        for vals in [[r[key] for r in group]]}
    write(output/'summary.json', dict(status='SCORED_COMPLETE', run_id=RUN, seeds=SEEDS, results=rows))


def watch(workspace, dataset):
    base = workspace / 'local_artifacts'
    output = base / RUN / 'readout'
    output.mkdir(exist_ok=True, parents=True)
    root = PurePosixPath(read(output.parent/'release/submit.json')['run_root'])
    if root.name != RUN or root.parent.name != 'runs':
        raise ValueError('Wrong immutable run')
    conn = [_ssh_program(), '-F', str(workspace/'tools/n607_ssh_config'), '-T',
            '-o', 'BatchMode=yes', '-o', 'ConnectTimeout=10', 'N607']
    allowed = {row_name(m,s):(m,s) for m in METHODS for s in SEEDS}
    for seed in SEEDS:
        dest = output / f'scores-pamf-{seed}.json'
        if not dest.exists():
            record = score(pamf_matrix(base, seed), dataset, output, 'pamf', seed)
            prior = read(base/PAMF/'readout/scores/scores.json')['readouts']['full_native']['direct'][str(seed)]
            if {v:r['correct'] for v,r in record['views'].items()} != prior['correct_by_scene']:
                raise ValueError('Direct PAMF prior scores differ')
            write(dest, record)
    while True:
        try:
            state = json.loads(subprocess.check_output([*conn, f'cat {root}/state.json'],
                timeout=25, **_quiet_child_options()))
            for row in state.get('completed', []):
                method, seed = allowed[row]
                dest = output/f'scores-{row}.json'
                if dest.exists():
                    continue
                folder = receive_row(conn, root, output, row)
                result = score(matrix(folder, method, seed), dataset, output, method, seed)
                if seed == OLD:
                    old = read(Path(__file__).with_name('five_recipes.json'))[method]['root']
                    prior = read(base/PurePosixPath(old).name/'readout'/dest.name)
                    if result['views']['clean']['correct'] != prior['correct']:
                        raise ValueError('Frozen prior clean result differs')
                result['source'] = read(folder/'source.json')
                write(dest, result)
                print('SCORED', row, result['clean'], result['six'], flush=True)
            if state['status']=='FAILED':
                raise RuntimeError(state['errors'] if 'errors' in state else state['error'])
            if state['status']=='PREDICTIONS_FROZEN':
                if set(state['completed']) != set(allowed):
                    raise ValueError('Missing rows')
                return summary(output)
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired) as exc:
            print('SSH read interrupted:', exc, flush=True)
        time.sleep(55)


if __name__ == '__main__':
    watch(Path(sys.argv[1]), Path(sys.argv[2]))

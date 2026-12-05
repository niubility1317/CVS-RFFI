"""Release and independently score the author-method LoRa PL experiment."""
import argparse
from io import BytesIO
import json
import os
from pathlib import Path, PurePosixPath
import shlex
import statistics
import subprocess
import tarfile
import time
import zipfile

import numpy as np

from experiments.cric_dura_comparison.io import read, write
from .data import CLASSES, TARGET, label_ids, packet_indices, recording
from .full_packet_data import LIMIT
from .full_packet_publish import DATA_RUN
from .publish import release, release_commit
from .ra_author_pl import PILOT, RUN
from .scoring import macro_f1


def _quiet_child_options():
    return {"creationflags": subprocess.CREATE_NO_WINDOW} if os.name == "nt" else {}


def _ssh_program():
    # Windows OpenSSH can require a console on this host; Git's OpenSSH works
    # with CREATE_NO_WINDOW and the same authorized N607 configuration.
    if os.name == "nt":
        git_ssh = Path(os.environ.get("ProgramFiles", "C:/Program Files"))/"Git/usr/bin/ssh.exe"
        if git_ssh.is_file():
            return str(git_ssh)
    return "ssh"


def publish(repo, output, context, ssh_config, *, run_id=RUN,
            runner='experiments.pamf_lora_main.ra_author_pl'):
    ctx = read(context)
    project = PurePosixPath(ctx['project'])
    native = project / 'releases' / f'{DATA_RUN}-release' / 'data'
    rt = dict(project=str(project), python=ctx['python'], frozen_sources={},
              run_id=run_id, code_commit=release_commit(repo), runner=runner,
              release_root=str(project / 'releases' / f'{run_id}-release'),
              run_root=str(project / 'runs' / run_id),
              source_root=str(native / 'source'), target_root=str(native / 'target'),
              allowed_gpus=[6, 4, 2, 7, 0, 1, 3, 5], max_compute_processes=4)
    release(repo, output, rt, ssh_config)


def frozen_row(folder, seed, variant):
    declaration = dict(status='PREDICTIONS_FROZEN', seed=seed, variant=variant, views=['clean'],
                       receivers=list(TARGET), per_receiver=LIMIT, target_truth_read=False)
    if read(folder / 'complete.json') != declaration:
        raise ValueError('Prediction row is incomplete or has the wrong data contract')
    chunks = []
    for rx in TARGET:
        pred = np.load(folder / f'{rx}__clean__direct.npy', allow_pickle=False)
        if (pred.shape != (LIMIT,) or pred.dtype.kind not in 'iu'
                or (pred < 0).any() or (pred >= len(CLASSES)).any()):
            raise ValueError(f'Malformed frozen predictions for {rx}')
        chunks.append(pred)
    return np.concatenate(chunks)


def receive_row(connection, run_root, output, row_id):
    row = output / 'predictions' / row_id
    if row.exists():
        return row
    root = shlex.quote(str(run_root))
    raw = subprocess.check_output([*connection, f'tar -czf - -C {root} predictions/{row_id}'],
                                  timeout=120, **_quiet_child_options())
    with tarfile.open(fileobj=BytesIO(raw), mode='r:gz') as archive:
        for member in archive:
            name = PurePosixPath(member.name)
            if name.parts[:2] != ('predictions', row_id) or '..' in name.parts:
                raise ValueError('Unexpected prediction archive member')
            if member.isdir():
                continue
            if not member.isfile() or name.suffix not in ('.json', '.npy'):
                raise ValueError('Unexpected prediction artifact type')
            path = output.joinpath(*name.parts)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open('xb') as dest:
                dest.write(archive.extractfile(member).read())
    return row


def score_row(folder, seed, variant, dataset, scratch, *, run_id=RUN):
    pred = frozen_row(folder, seed, variant)
    labels = []
    with zipfile.ZipFile(dataset / 'multiple_receiver_test.zip') as archive:
        for index, rx in enumerate(TARGET):
            with recording(archive, f'{rx}_test.h5', scratch) as h5:
                labels.append(label_ids(h5, LIMIT)[packet_indices(LIMIT, index)])
    truth = np.concatenate(labels)
    correct = pred == truth
    by_rx = correct.reshape(len(TARGET), LIMIT).mean(axis=1)
    return dict(status='SCORED_COMPLETE', run_id=run_id, seed=seed, variant=variant, truth_last=True,
                n=len(truth), correct=int(correct.sum()), accuracy=float(correct.mean()),
                macro_f1=macro_f1(truth, pred),
                by_rx={rx: float(by_rx[index]) for index, rx in enumerate(TARGET)},
                by_tx={str(tx): float(correct[truth == index].mean())
                       for index, tx in enumerate(CLASSES)})


def watch_score(submit, ssh_config, dataset, output, *, run_id=RUN, variants=('pl', 'sup')):
    root = PurePosixPath(read(submit)['run_root'])
    if not root.is_absolute() or root.name != run_id or root.parent.name != 'runs':
        raise ValueError('Unexpected author-method run root')
    if not (dataset / 'multiple_receiver_test.zip').is_file():
        raise FileNotFoundError('The separate local LoRa scoring archive is missing')
    output.mkdir(parents=True, exist_ok=True)
    conn = [_ssh_program(), '-F', str(ssh_config), '-T', '-o', 'BatchMode=yes',
            '-o', 'ConnectTimeout=10', 'N607']
    errors = 0
    while True:
        try:
            raw = subprocess.check_output([*conn, f'cat {shlex.quote(str(root))}/state.json'],
                                          timeout=20, **_quiet_child_options())
            state = json.loads(raw.decode('utf-8'))
            errors = 0
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired, json.JSONDecodeError):
            errors += 1
            if errors >= 3:
                raise
            time.sleep(20)
            continue
        for row_id in state.get('completed', []):
            variant, raw_seed = row_id.split('-', 1)
            seed = int(raw_seed)
            if variant not in variants or seed not in (PILOT, 2026092701, 2026092703):
                raise ValueError('Unexpected scored row')
            score_file = output / f'scores-{row_id}.json'
            if score_file.exists():
                continue
            row = receive_row(conn, root, output, row_id)
            result = score_row(row, seed, variant, dataset, output, run_id=run_id)
            write(score_file, result)
            print('RA_AUTHOR_SCORED', row_id, result['correct'], '/', result['n'], flush=True)
        if state['status'] == 'FAILED':
            raise RuntimeError(state['error'])
        if state['status'] == 'PREDICTIONS_FROZEN':
            seeds = state['seeds']
            scores = {variant: [read(output / f'scores-{variant}-{seed}.json') for seed in seeds]
                      for variant in variants}
            summary = dict(status='SCORED_COMPLETE', run_id=run_id, seeds=seeds, methods={})
            if set(variants) == {'pl', 'sup'}:
                summary['paired_accuracy_difference'] = [scores['pl'][i]['accuracy'] - scores['sup'][i]['accuracy']
                                                         for i in range(len(seeds))]
            for variant, rows in scores.items():
                accuracy = [score['accuracy'] for score in rows]
                f1 = [score['macro_f1'] for score in rows]
                summary['methods'][variant] = dict(accuracy_mean=statistics.mean(accuracy),
                    accuracy_sample_sd=statistics.stdev(accuracy) if len(accuracy) > 1 else None,
                    macro_f1_mean=statistics.mean(f1),
                    macro_f1_sample_sd=statistics.stdev(f1) if len(f1) > 1 else None, results=rows)
            write(output / 'summary.json', summary)
            print('RA_AUTHOR_ALL_SCORED', output / 'summary.json', flush=True)
            return
        time.sleep(30)


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    actions = parser.add_subparsers(dest='kind', required=True)
    for command, fields in (('publish', ('repo', 'output', 'context', 'ssh-config')),
                            ('watch-score', ('submit', 'ssh-config', 'dataset', 'output'))):
        action = actions.add_parser(command)
        for field in fields:
            action.add_argument(f'--{field}', type=Path, required=True)
    arguments = vars(parser.parse_args())
    kind = arguments.pop('kind')
    {'publish': publish, 'watch-score': watch_score}[kind](**arguments)

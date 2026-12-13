"""Publish the fixed W24 matrix and score each row in an independent local process."""
import argparse
from io import BytesIO
import json
from pathlib import Path, PurePosixPath
import subprocess
import tarfile
import time
import zipfile

import numpy as np
from experiments.cric_dura_comparison.io import read, write
from .data import TARGET, CLASSES, label_ids, packet_indices, recording
from .full_packet_data import LIMIT
from .full_packet_publish import DATA_RUN
from .publish import release, release_commit
from .scoring import macro_f1
from .tri_clean95 import NATIVE_WIDE_RUN, NATIVE_WIDE_ROWS
from .tri_clean95_delivery import frozen_predictions
from .wisig_w24 import RUN, ROWS, SEED, DETAIL_RUN, DETAIL_ROWS, TUNE_RUN, TUNE_ROWS
from .wisig_w24 import SUPPLEMENT_RUN, SUPPLEMENT_ROWS, SUPPLEMENT_SEEDS, row_seed


def publish(repo, output, context, ssh_config, detail=False, tune=False, supplement=False):
    ctx = read(context)
    rt = {k:ctx[k] for k in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    data = project/'releases'/f'{DATA_RUN}-release'/'data'
    run = SUPPLEMENT_RUN if supplement else TUNE_RUN if tune else DETAIL_RUN if detail else RUN
    rt.update(run_id=run,code_commit=release_commit(repo),runner='experiments.pamf_lora_main.wisig_w24',
              release_root=str(project/'releases'/f'{run}-release'),run_root=str(project/'runs'/run),
              parent_root=str(project/'runs'/DATA_RUN),source_root=str(data/'source'),
              native_target_root=str(data/'target'),fixed_clean_cache=str(project/'runs'/NATIVE_WIDE_RUN/'clean_cache'),
              allowed_gpus=[6,4,3,1,5,0,2,7],max_workers=6,max_compute_processes=6,min_free_mib=4096)
    if detail:
        rt.update(allowed_gpus=[4,3,1,6,0,5,2,7],min_free_mib=6144,max_workers=4)
    if tune:
        rt.update(allowed_gpus=[1,5,2,7], min_free_mib=5120, max_workers=4)
    if supplement:
        rt.update(allowed_gpus=[0,2,5,6,3,7,1,4], min_free_mib=5120, max_workers=2)
    release(repo,output,rt,ssh_config)


def fetch(conn, command):
    for attempt in range(3):
        try:
            return subprocess.check_output([*conn,command],timeout=45)
        except (subprocess.CalledProcessError,subprocess.TimeoutExpired):
            if attempt == 2:
                raise
            time.sleep(20)


def collect_row(conn, root, output, name, rows):
    paths = [f'predictions/{name}'] + [f'F/{name}/{item}' for item in
            ('complete.json','resolved.json','epochs.jsonl','initial.json')]
    blob = fetch(conn, f"tar -czf - -C {root} " + " ".join(paths) + f" logs/train-{name}.log logs/predict-{name}.log")
    with tarfile.open(fileobj=BytesIO(blob),mode='r:gz') as archive:
        for entry in archive:
            p = PurePosixPath(entry.name)
            if p.is_absolute() or '..' in p.parts or p.parts[0] not in ('predictions','F','logs'):
                raise ValueError('Unexpected W24 result path')
            if entry.isdir():
                continue
            if not entry.isfile() or p.suffix not in ('.npy','.json','.jsonl','.log'):
                raise ValueError('Unexpected W24 result file')
            dest = output/p
            dest.parent.mkdir(exist_ok=True,parents=True)
            with dest.open('xb') as handle:
                handle.write(archive.extractfile(entry).read())
    return frozen_predictions(output,[name],qualified_rows=rows,expected_seed=row_seed(name))[name]


def paired(truth, old, pred):
    prior = old == truth
    current = pred == truth
    def report(mask):
        a,b = prior[mask],current[mask]
        return dict(n=len(a),correct=int(b.sum()),accuracy=float(b.mean()),original=int(a.sum()),
                    repairs=int((~a & b).sum()),harms=int((a & ~b).sum()),net=int(b.sum()-a.sum()))
    rx = np.repeat(np.arange(len(TARGET)),LIMIT)
    return dict(**report(slice(None)),macro_f1=macro_f1(truth,pred),
                by_rx={name:report(rx==i) for i,name in enumerate(TARGET)},
                by_tx={str(tx):report(truth==i) for i,tx in enumerate(CLASSES)},
                confusion=np.bincount(truth*10+pred,minlength=100).reshape(10,10).tolist())


def score(submit, output, dataset, ssh_config, baseline):
    root = read(submit)['run_root']
    run = PurePosixPath(root).name
    if run not in (RUN,DETAIL_RUN,TUNE_RUN,SUPPLEMENT_RUN):
        raise ValueError('Wrong W24 release')
    rows = {RUN:ROWS,DETAIL_RUN:DETAIL_ROWS,TUNE_RUN:TUNE_ROWS,SUPPLEMENT_RUN:SUPPLEMENT_ROWS}[run]
    conn = ['ssh','-F',str(ssh_config),'-T','-o','BatchMode=yes','-o','ConnectTimeout=10','N607']
    output.mkdir(exist_ok=False,parents=True)
    old = frozen_predictions(baseline,['phase_native24'],qualified_rows=NATIVE_WIDE_ROWS)['phase_native24']
    scores = {}
    while len(scores) < len(rows):
        command = (f"cd {root} && cat state.json && echo END_STATE && "
                   "if test -d predictions; then find predictions -mindepth 2 -name complete.json -print; fi")
        raw = fetch(conn,command)
        state,files = raw.decode().split('END_STATE')
        state = json.loads(state)
        ready = {PurePosixPath(f).parent.name for f in files.splitlines() if f}
        for name in rows:
            if name in scores or name not in ready:
                continue
            pred = collect_row(conn,root,output,name,rows)
            # Open truth only after validating this row's 15 arrays and prediction declaration.
            truth = []
            with zipfile.ZipFile(dataset/'multiple_receiver_test.zip') as archive:
                for i,rx in enumerate(TARGET):
                    with recording(archive,f'{rx}_test.h5',output) as h5:
                        truth.append(label_ids(h5,LIMIT)[packet_indices(LIMIT,i)])
            truth = np.concatenate(truth)
            if int((old==truth).sum()) != 28146:
                raise ValueError('W24 baseline and benchmark differ')
            scores[name] = paired(truth,old,pred)
            write(output/f'score-{name}.json',dict(method=name,seed=row_seed(name),truth_last=True,**scores[name]))
            print('SCORED',name,scores[name]['correct'],flush=True)
        if state['status'] == 'FAILED':
            raise RuntimeError(state['error'])
        if len(scores) < len(rows):
            time.sleep(45)
    seeds = dict(seeds=SUPPLEMENT_SEEDS) if run==SUPPLEMENT_RUN else dict(seed=SEED)
    write(output/'scores.json',dict(status='SCORED_COMPLETE',views=['clean'],
                                   truth_last=True,results=scores,**seeds))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest='command',required=True)
    for name,fields in [('publish',('repo','output','context','ssh-config')),
                        ('score',('submit','output','dataset','ssh-config','baseline'))]:
        p = commands.add_parser(name)
        if name == 'publish':
            variant = p.add_mutually_exclusive_group()
            variant.add_argument('--detail',action='store_true')
            variant.add_argument('--tune',action='store_true')
            variant.add_argument('--supplement',action='store_true')
        for field in fields:
            p.add_argument('--'+field,type=Path,required=True)
    kwargs = vars(parser.parse_args())
    kind = kwargs.pop('command')
    {'publish':publish,'score':score}[kind](**kwargs)

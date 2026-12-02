"""Evaluate the fixed original R02/R07 readout on the full WiSig Main matrix."""

import argparse
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_recent_formal as recent
from experiments.pamf_lora_main import dura_real_gain_stationary_prior_formal as formal
from experiments.pamf_lora_main import dura_real_gain_supervised_front_run as front
from experiments.pamf_restoration.models import complex_iq, pair


DATASET = front.DATASET
RUNS = {DATASET: '20261202-phase1-wisig-original-front-formal-s2026121479-r01'}
SOURCE_RUN = front.RUNS[DATASET]
GPUS = (2, 5, 6)
MINIMUM_FREE_MIB = 8192


def load_source_fit(rt, original):
    source = Path(rt['project']) / 'runs' / SOURCE_RUN
    proof = read(source / 'fit.json')
    if any(proof.get(name) != value for name, value in front.expected(DATASET).items()):
        raise ValueError('The original registered supervised source fit is required')
    if read(source / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('Expected the intact source fit and two-view prediction record')
    checkpoint = torch.load(source / 'model.pt', map_location=front.earlier.base.DEVICE, weights_only=True)
    if checkpoint['proof'] != proof:
        raise ValueError('Source checkpoint and training provenance differ')
    model = front.SupervisedFrontRecovery(original, proof['source_anchor']).to(front.earlier.base.DEVICE)
    model.load_state_dict(checkpoint['model'], strict=True)
    return front.fixed_front_control(model), proof


@torch.no_grad()
def predict(rt, shard):
    numerical_policy()
    root = Path(rt['run_root'])
    base = front.earlier.base
    archive, source, ids, inherited, reader = base.bind_source(rt)
    model, proof = load_source_fit(rt, inherited)
    del inherited

    def recover(raw):
        return model.recover(raw)[0]

    def decisions(raw):
        wave = archive.joint.as_complex(np.array(raw, copy=True))
        output = recover(wave)
        if output.shape != wave.shape or output.dtype != wave.dtype or not bool(output.isfinite().all()):
            raise ValueError('Expected finite native 256-point WiSig IQ')
        logits = reader(output)
        if logits.shape != (len(wave), formal.CLASSES[DATASET]) or not bool(logits.isfinite().all()):
            raise ValueError('Expected the frozen six-way default-head scores')
        return np.from_dlpack(logits.argmax(-1).to(torch.int16).cpu()).copy()

    sample = archive.joint.source_io.packet_arrays(source, ids[:2], DATASET)
    wave = archive.joint.as_complex(np.array(sample, copy=True))
    torch.testing.assert_close(complex_iq(model(pair(wave))), recover(wave), atol=0, rtol=0)
    batch = formal.source_smoke(decisions, sample, DATASET)
    print('ORIGINAL_FRONT_FORMAL_SOURCE_SMOKE_PASS', shard, batch, flush=True)
    if shard == 0:
        from experiments.pamf_lora_main.dura_real_gain_spectral_prior_run import latency

        deployment = dict(source_run=SOURCE_RUN, source_fit=proof, restored_modules=['R02', 'R07'])
        write(root / 'source-training.json', deployment)
        with (root / 'model.pt').open('xb') as stream:
            torch.save(dict(model=model.state_dict(), **deployment), stream)
        latency(root, DATASET, sample[:1], lambda raw: (None, recover(raw)), reader)
    details = formal.predict_wisig(rt, decisions, batch, shard, len(GPUS))
    write(root / f'shard-{shard}-frozen.json',
          dict(status='PREDICTIONS_FROZEN', shard=shard, views=list(formal.VIEWS),
               target_truth_read=False, batch=batch, peak_cuda_bytes=torch.cuda.max_memory_allocated(), **details))


def dispatch(rt, runtime):
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        rows = subprocess.check_output(['nvidia-smi', '--query-gpu=index,memory.free',
                                        '--format=csv,noheader,nounits'], text=True)
        free = {int(index): int(mib) for index, mib in (row.split(',') for row in rows.splitlines())}
        if any(free[gpu] < MINIMUM_FREE_MIB for gpu in GPUS):
            raise RuntimeError('A registered GPU has insufficient free memory')
        workers = []
        for shard, gpu in enumerate(GPUS):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1')
            command = [sys.executable, '-u', '-m', __spec__.name, 'predict', str(runtime), str(shard)]
            with (root / f'predict-{shard}.log').open('x', encoding='utf8') as log:
                workers.append(subprocess.Popen(command, env=env, stdin=subprocess.DEVNULL, stdout=log,
                                                stderr=subprocess.STDOUT))
        write(root / 'state.json', dict(status='PREDICT', pids=[p.pid for p in workers], gpus=list(GPUS)))
        codes = [worker.wait() for worker in workers]
        if any(codes):
            raise RuntimeError(f'Formal prediction shard failure {codes}')
        formal.freeze(rt, workers=len(GPUS), source_run=SOURCE_RUN)
        write(root / 'state.json', dict(status='PREDICTIONS_FROZEN', gpus=list(GPUS)), exclusive=False)
    except Exception as error:
        write(root / 'state.json', dict(status='FAILED', error=str(error)), exclusive=False)
        raise


def score(project, output):
    if os.environ.get('CUDA_VISIBLE_DEVICES') != '' or output.exists():
        raise ValueError('Independent CPU scoring requires an unused output')
    runs = project / 'runs'
    lora = runs / recent.RUNS['lora'] / 'r07_echo'
    formal.validate_frozen(lora, 30000, 'fusion')
    root = runs / RUNS[DATASET]
    if read(root / 'state.json')['status'] != 'PREDICTIONS_FROZEN':
        raise ValueError('The full seven-view WiSig matrix must be frozen')
    meta = formal.validate_frozen(root, formal.WISIG_COUNT, 'fusion')
    if meta['source_run'] != SOURCE_RUN or meta['target_fitting']:
        raise ValueError('Unexpected formal model provenance')
    formal.score_wisig(project, output, candidate_run=RUNS[DATASET],
                       exclude_panels=(SOURCE_RUN, front.EXCLUDED_PANEL), expected_excluded=1200)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    actions.add_parser('dispatch').add_argument('runtime', type=Path)
    predict_parser = actions.add_parser('predict')
    predict_parser.add_argument('runtime', type=Path)
    predict_parser.add_argument('shard', type=int)
    publish = actions.add_parser('publish')
    for name in ('repo', 'output', 'context', 'ssh-config'):
        publish.add_argument('--' + name, required=True, type=Path)
    truth = actions.add_parser('score')
    truth.add_argument('--project', required=True, type=Path)
    truth.add_argument('--output', required=True, type=Path)
    args = parser.parse_args()
    if args.action == 'publish':
        front.earlier.base.publish(args.repo, args.output, args.context, args.ssh_config, DATASET,
                                   runner=__spec__.name, runs_by_dataset=RUNS, panel_history=(),
                                   additional_sources=(f'{SOURCE_RUN}/fit.json', f'{SOURCE_RUN}/model.pt'))
    elif args.action == 'score':
        score(args.project, args.output)
    else:
        rt = read(args.runtime)
        if rt['run_id'] != RUNS[DATASET] or rt['dataset'] != DATASET:
            raise ValueError('Unexpected registered formal WiSig runtime')
        if args.action == 'dispatch':
            dispatch(rt, args.runtime)
        elif 0 <= args.shard < len(GPUS) and os.environ.get('CUDA_VISIBLE_DEVICES') == str(GPUS[args.shard]):
            predict(rt, args.shard)
        else:
            raise ValueError('Unexpected registered worker assignment')


if __name__ == '__main__':
    main()

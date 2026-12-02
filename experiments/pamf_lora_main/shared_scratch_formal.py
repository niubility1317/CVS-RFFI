"""Freeze scratch-candidate predictions and combine exact same-packet controls."""

import argparse
from pathlib import Path, PurePosixPath
import os
import subprocess
import sys
import time

import numpy as np
import torch

from experiments.cric_dura_comparison.io import read, write
from experiments.cric_dura_comparison.evaluation import handle
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main import shared_jointfailure_formal as formal
from experiments.pamf_lora_main.shared_jointfailure_formal_retry import threaded_views
from experiments.pamf_lora_main.shared_practical_urban_run import complex_packet, source_teacher
from experiments.pamf_lora_main import shared_scratch_train as source_run
from experiments.pamf_lora_main.shared_scratch_model import ScratchDuraRealGain

RUN = '20261129-phase1-shared-scratch-formal-s2026112963-r01'
BASELINE = '20261129-phase1-shared-jointfailure-formal-s2026112957-r03'


def combine_controls(control, candidate, count, classes):
    formal.validate_matrix({'view': control}, ('view',), count=count, classes=classes)
    if (candidate.shape != (count,) or candidate.dtype != np.int16 or
            candidate.min() < 0 or candidate.max() >= classes):
        raise ValueError('Invalid scratch-candidate packet predictions')
    merged = np.concatenate((control[:4], candidate[None]), axis=0)
    formal.validate_matrix({'view': merged}, ('view',), count=count, classes=classes)
    return merged


def load_candidate(project, dataset):
    folder = project/'runs'/source_run.RUN/dataset
    proof = read(folder/'fit.json')
    checkpoint = torch.load(folder/'model.pt', map_location=DEVICE, weights_only=True)
    if (checkpoint['proof'] != proof or proof['status'] != 'SOURCE_FROZEN' or
            (proof['dataset'], proof['seed'], proof['steps']) != (dataset, source_run.SEED, source_run.STEPS) or
            proof['initialization'] != 'random_restorer_no_restoration_checkpoint' or
            any(proof[key] for key in ('TX_reads', 'V_reads', 'target_reads'))):
        raise ValueError('Expected this dataset fixed scratch source checkpoint')
    model = ScratchDuraRealGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['model'], strict=True)
    return model


@torch.no_grad()
def worker(runtime, dataset, *, part=None, render_lora=None, batch_size=None, profile=None,
           source_smoke=None, wisig_parts=None):
    rt = read(runtime)
    project, root = Path(rt['project']), Path(rt['run_root'])
    source, ids = source_run.source_data(rt, dataset)
    teacher = source_teacher(rt, dataset)
    model = load_candidate(project, dataset)
    original_batch = 4 if dataset == 'lora' else 32
    batch_size = original_batch if batch_size is None else batch_size

    def decide(batch):
        signal = as_complex(batch)
        prediction = teacher(model(signal)).argmax(1)
        result = np.asarray(prediction.cpu().tolist(), dtype=np.int16)
        if result.shape != (len(signal),):
            raise ValueError('Expected one frozen default-head prediction per packet')
        return result

    smoke_input = source[np.asarray(ids[:2])]
    if source_smoke is not None:
        source_smoke(model, as_complex(smoke_input))
    if decide(smoke_input).shape != (2,):
        raise ValueError('Source-U no-query checkpoint smoke failed')
    if batch_size != original_batch:
        sample_batch = source[np.asarray(ids[:batch_size])]
        previous = np.concatenate([decide(sample_batch[i:i+original_batch])
                                   for i in range(0, len(sample_batch), original_batch)])
        if not np.array_equal(decide(sample_batch), previous):
            raise ValueError('New prediction batch changes the frozen source decisions')
    print('SCRATCH_FORMAL_NO_QUERY_SMOKE', dataset, 'PASS', flush=True)
    if profile is not None:
        profile(as_complex(source[np.asarray(ids[:1])]), model, teacher)
    destination = root/'candidate'/dataset
    destination.mkdir(parents=True, exist_ok=part is not None)
    if dataset == 'lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint
        from experiments.pamf_lora_main.w24_native_full import TARGET
        sample = np.stack([complex_packet(source[int(index)], 8192) for index in ids[:2]])
        serial = np.stack([joint.channel_job('practical_low_urban', 'b200_1', item)
                           for item in enumerate(sample)])
        threaded = threaded_views(joint.channel_job, 'practical_low_urban', 'b200_1', sample, rt['cpu_workers'])
        if not np.array_equal(serial, threaded):
            raise ValueError('Threaded source channel differs from the registered serial channel')
        if render_lora is not None and not np.array_equal(serial, render_lora('practical_low_urban', 'b200_1', sample)):
            raise ValueError('Process renderer differs on the registered source channel')
        target = project/'releases'/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'
        joint.target_contract(target)
        cache = Path(rt['lora_practical_cache']) if 'lora_practical_cache' in rt else None
        if cache is not None:
            from experiments.pamf_lora_main import lora_practical_cache
            from experiments.pamf_lora_main.lora_native_channel import channel_job as cache_channel_job
            from leo_practical import channel

            simulator = Path(rt['frozen_sources']['G']) / 'code'
            lora_practical_cache.check(cache, target, simulator)
            if Path(channel.__file__).resolve().parent.parent != simulator.resolve():
                raise ValueError('Cached observations require the same registered practical channel')
            cached_route = np.stack([cache_channel_job('practical_low_urban', 'b200_1', item)
                                     for item in enumerate(sample)])
            if not np.array_equal(serial, cached_route):
                raise ValueError('The cache renderer differs from the registered channel')
        receivers = TARGET if part is None else part[1]
        if not receivers or len(set(receivers)) != len(receivers) or not set(receivers) <= set(TARGET):
            raise ValueError('Invalid formal LoRa receiver shard')
        for receiver in receivers:
            folder = destination/receiver
            folder.mkdir()
            raw = joint.native(target, receiver, formal.LORA_N)
            for view in formal.VIEWS:
                if view == 'clean':
                    obs = raw
                elif cache is not None:
                    obs = lora_practical_cache.load_view(cache, receiver, view)
                elif render_lora is not None:
                    obs = render_lora(view, receiver, raw)
                else:
                    obs = threaded_views(joint.channel_job, view, receiver, raw, rt['cpu_workers'])
                values = np.concatenate([decide(obs[i:i+batch_size]) for i in range(0, formal.LORA_N, batch_size)])
                formal.save_array(folder/(view+'.npy'), values)
                print('SCRATCH_FORMAL_PREDICTED', dataset, receiver, view, len(values), flush=True)
    else:
        cfg = read(project/'runs'/'20261027-phase1-pamf-repl-shuffled-views-m16-r02'/'configs'/
                   'predict__main_split-repl-shuffled_time-3view-s2026092701.json')
        parent = project/'runs'/'20261123-phase1-wisig-r69-paired-main-m6-r01'/'full_views'
        ranges = ({split: (split, 0, count) for split, count in formal.SPLITS.items()}
                  if wisig_parts is None else wisig_parts)
        splits = tuple(ranges) if part is None else part[1]
        if not splits or len(set(splits)) != len(splits) or not set(splits) <= set(ranges):
            raise ValueError('Invalid formal WiSig split shard')
        for name in splits:
            split, begin, end = ranges[name]
            count = formal.SPLITS[split]
            if not 0 <= begin < end <= count or Path(name).name != name:
                raise ValueError('Invalid registered WiSig row range')
            folder = destination/name
            folder.mkdir()
            manifest, physical_ids, positions = handle(parent/split, cfg['classes'])
            if manifest['channel'] != 'full/post_sync/noeq' or len(physical_ids) != count:
                raise ValueError('Wrong registered WiSig observation contract')
            select = np.arange(count) if positions is None else positions
            formal.save_array(folder/'ids.npy', physical_ids[begin:end])
            for view in formal.VIEWS:
                path = Path(manifest['clean_ref']) if view == 'clean' else Path(manifest['observations_root'])/(view+'.npy')
                obs = np.load(path, mmap_mode='r', allow_pickle=False)
                if obs.shape[1:] != (2, 256) or obs.dtype != np.float32:
                    raise ValueError('Wrong WiSig observation representation')
                values = np.concatenate([decide(obs[select[i:min(i+batch_size, end)]]) for i in range(begin, end, batch_size)])
                formal.save_array(folder/(view+'.npy'), values)
                print('SCRATCH_FORMAL_PREDICTED', dataset, name, view, len(values), flush=True)
    receipt = dict(status='CANDIDATE_PREDICTIONS_FROZEN', dataset=dataset,
                   candidate=source_run.RUN, truth_read=False)
    if part is not None:
        receipt['members'] = list(part[1])
    write(destination/('complete.json' if part is None else part[0]+'.json'), receipt)


def assemble(root, project):
    from experiments.pamf_lora_main.w24_native_full import TARGET
    baseline = project/'runs'/BASELINE
    if read(baseline/'state.json').get('status') != 'ALL_FORMAL_PREDICTIONS_FROZEN':
        raise ValueError('All same-packet control predictions must be fixed')
    formal.verify_complete(baseline, project)
    for dataset in ('lora', 'wisig'):
        expected = dict(status='CANDIDATE_PREDICTIONS_FROZEN', dataset=dataset,
                        candidate=source_run.RUN, truth_read=False)
        if read(root/'candidate'/dataset/'complete.json') != expected:
            raise ValueError('Incomplete scratch candidate predictions')
        (root/dataset).mkdir()
    for rx in TARGET:
        (root/'lora'/rx).mkdir()
        for view in formal.VIEWS:
            old = np.load(baseline/'lora'/rx/(view+'.npy'), allow_pickle=False)
            new = np.load(root/'candidate'/'lora'/rx/(view+'.npy'), allow_pickle=False)
            formal.save_array(root/'lora'/rx/(view+'.npy'), combine_controls(old, new, formal.LORA_N, 10))
    for split, count in formal.SPLITS.items():
        (root/'wisig'/split).mkdir()
        old_ids = np.load(baseline/'wisig'/split/'ids.npy', allow_pickle=False)
        new_ids = np.load(root/'candidate'/'wisig'/split/'ids.npy', allow_pickle=False)
        if not np.array_equal(old_ids, new_ids):
            raise ValueError('Control and candidate WiSig physical IDs differ')
        formal.save_array(root/'wisig'/split/'ids.npy', old_ids)
        for view in formal.VIEWS:
            old = np.load(baseline/'wisig'/split/(view+'.npy'), allow_pickle=False)
            new = np.load(root/'candidate'/'wisig'/split/(view+'.npy'), allow_pickle=False)
            formal.save_array(root/'wisig'/split/(view+'.npy'), combine_controls(old, new, count, 6))
    write(root/'lora'/'complete.json', dict(status='PREDICTIONS_FROZEN', receivers=list(TARGET),
          count_per_receiver=formal.LORA_N, views=list(formal.VIEWS), modes=list(formal.modes_for('lora')),
          truth_read=False, candidate=source_run.RUN,
          unavailable_exact_checkpoint_reference=['original fixed DURA v1 under LoRa contract']))
    write(root/'wisig'/'complete.json', dict(status='PREDICTIONS_FROZEN', splits=formal.SPLITS,
          views=list(formal.VIEWS), modes=list(formal.modes_for('wisig')), truth_read=False, candidate=source_run.RUN))
    old_parent = formal.PARENT
    try:
        formal.PARENT = source_run.RUN
        formal.verify_complete(root, project)
    finally:
        formal.PARENT = old_parent


def dispatch(runtime):
    rt = read(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    try:
        for parent in (project/'runs'/source_run.RUN,):
            while True:
                state = read(parent/'state.json')
                if state['status'] == 'FAILED':
                    raise RuntimeError('Scratch source training failed')
                if state['status'] == 'SOURCE_FROZEN':
                    break
                write(root/'state.json', dict(status='WAIT_SOURCE_FROZEN', target_truth_read=False), exclusive=False)
                time.sleep(30)
        while True:
            gpus = [gpu for gpu in free_gpus() if gpu in rt['allowed_gpus']]
            if len(gpus) >= 2:
                break
            write(root/'state.json', dict(status='WAIT_REGISTERED_GPUS', target_truth_read=False), exclusive=False)
            time.sleep(30)
        jobs = {}
        for dataset, gpu in zip(('lora', 'wisig'), gpus[:2], strict=True):
            env = dict(os.environ, CUDA_VISIBLE_DEVICES=str(gpu), OMP_NUM_THREADS='2', OPENBLAS_NUM_THREADS='1', MKL_NUM_THREADS='2')
            with (root/f'{dataset}-worker.log').open('x', encoding='utf-8') as log:
                jobs[dataset] = subprocess.Popen([sys.executable, '-u', '-m', __spec__.name, 'worker', str(runtime), dataset],
                                                 env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT)
        failures = {}
        while jobs:
            for dataset, job in list(jobs.items()):
                code = job.poll()
                if code is not None:
                    if code:
                        failures[dataset] = code
                    del jobs[dataset]
            write(root/'state.json', dict(status='CANDIDATE_PREDICTING', workers={k: v.pid for k, v in jobs.items()},
                                         target_truth_read=False), exclusive=False)
            if jobs:
                time.sleep(10)
        if failures:
            raise RuntimeError(f'Scratch prediction failed: {failures}')
        baseline = project/'runs'/BASELINE
        while True:
            state = read(baseline/'state.json')
            if state['status'] == 'FAILED':
                raise RuntimeError('Matched baseline prediction failed')
            if state['status'] == 'ALL_FORMAL_PREDICTIONS_FROZEN':
                break
            write(root/'state.json', dict(status='WAIT_MATCHED_CONTROLS', target_truth_read=False), exclusive=False)
            time.sleep(30)
        assemble(root, project)
        write(root/'state.json', dict(status='ALL_FORMAL_PREDICTIONS_FROZEN', target_truth_read=False,
              datasets=['lora', 'wisig'], views=list(formal.VIEWS), controls_from=BASELINE), exclusive=False)
    except Exception as error:
        write(root/'state.json', dict(status='FAILED', error=str(error), target_truth_read=False), exclusive=False)
        raise


def publish(repo, output, context, ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit
    source = read(context)
    rt = {k: source[k] for k in ('project', 'python', 'frozen_sources')}
    project = PurePosixPath(rt['project'])
    runs, releases = project/'runs', project/'releases'
    rt.update(run_id=RUN, runner=__spec__.name, code_commit=release_commit(repo),
              release_root=str(releases/f'{RUN}-release'), run_root=str(runs/RUN), allowed_gpus=[3, 7], cpu_workers=4,
              external_releases=[str(runs/source_run.RUN), str(runs/BASELINE),
                                 str(releases/'20261122-phase1-lora-full-aligned-data-r01-release'/'data'/'target'),
                                 str(runs/'20261123-phase1-wisig-r69-paired-main-m6-r01')])
    release(repo, output, rt, ssh_config, archive_extras=('tools/r17_activation_factorization.py',))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    actions = parser.add_subparsers(dest='action', required=True)
    for phase in ('dispatch', 'worker'):
        child = actions.add_parser(phase)
        child.add_argument('runtime', type=Path)
        if phase == 'worker':
            child.add_argument('dataset', choices=('lora', 'wisig'))
    pub = actions.add_parser('publish')
    for field in ('repo', 'output', 'context', 'ssh-config'):
        pub.add_argument('--'+field, type=Path, required=True)
    args = vars(parser.parse_args())
    action = args.pop('action')
    {'dispatch': dispatch, 'worker': worker, 'publish': publish}[action](**args)

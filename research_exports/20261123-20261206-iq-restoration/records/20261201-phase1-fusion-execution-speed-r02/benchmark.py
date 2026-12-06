"""Execution equivalence on real source fits and previously exposed blind observations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

sys.path.insert(0, str(Path.cwd().resolve()))
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_joint_recovery_run as joint_run
from experiments.pamf_lora_main import dura_real_gain_phase_scratch_formal as phase
from experiments.pamf_lora_main import dura_real_gain_scratch_formal as formal

PROJECT = Path.cwd().parents[1]
OUT = Path(__file__).resolve().parent
STEPS = 40
WISIG_PROBE_COUNT = 2048
LORA_PROBE_COUNT = 256
SEED = joint_run.SEEDS
LO_VIEWS = ('clean', 'practical_low_urban')


def runtime(run):
    return read(PROJECT/'releases'/f'{run}-release'/'runtime.json')


def state_of(model, head):
    return {f'{group}.{name}': array.detach().cpu().clone()
            for group, module in (('model', model), ('gain', head))
            for name, array in module.state_dict().items()}


def bench_fit(dataset):
    joint_run.numerical_policy()
    rt = runtime(joint_run.RUNS[dataset])
    joint_run.fit(rt, smoke=True)
    joint_run.STEPS[dataset] = STEPS
    joint_run.WISIG_PER_DOMAIN = STEPS
    fit = joint_run.fit_lora if dataset == 'lora' else joint_run.fit_wisig
    timings, states, source_classes = {}, {}, {}
    for graph, tag in ((False, 'eager'), (True, 'graph')):
        torch.cuda.reset_peak_memory_stats()
        with torch.cuda.stream(torch.cuda.Stream()):
            torch.manual_seed(SEED[dataset])
            gain = joint_run.EvidenceGain().to(joint_run.DEVICE)
            started = monotonic()
            model, count, domains, loop, _, _ = fit(
                rt, gain, np.random.default_rng(SEED[dataset]), smoke=False, graph=graph)
        torch.cuda.synchronize()
        timings[tag] = dict(total=monotonic()-started, loop=monotonic()-loop,
                            prep=loop-started, peak_mib=torch.cuda.max_memory_allocated()/2**20)
        states[tag] = state_of(model, gain)
        with torch.no_grad():
            _, source, reader, _, recover = joint_run.bind(rt, gain.eval().requires_grad_(False), model.state_dict())
            source_classes[tag] = reader(recover(joint_run.as_complex(source))).tolist()
        del model, gain, reader, recover
        torch.cuda.empty_cache()
        print('FIT_MEASURED', dataset, tag, timings[tag], flush=True)
    baseline, accelerated = states['eager'], states['graph']
    assert baseline.keys() == accelerated.keys()
    max_difference = max(float((baseline[k]-v).abs().max()) for k,v in accelerated.items() if v.is_floating_point())
    for name, value in accelerated.items():
        torch.testing.assert_close(value, baseline[name], atol=2e-6, rtol=3e-5, msg=lambda e: f'{name} {e}')
    if source_classes['eager'] != source_classes['graph']:
        raise ValueError('The small source-only end-to-end classifications disagree')
    write(OUT/f'{dataset}-fit.json', dict(status='VERIFIED', dataset=dataset, steps=STEPS,
          authorized_unique_source=count, source_domains=domains, timings=timings,
          max_parameter_difference=max_difference, source_classes_equal=True))
    print('FIT_PARITY_PASS', dataset, max_difference, flush=True)


@torch.no_grad()
def bench_lora():
    from experiments.pamf_lora_main import dura_real_gain_lora_probe_action as cfg
    from experiments.pamf_lora_main.w24_native_full_channel import channel_job
    from experiments.pamf_lora_main.w24_native_spectral_innovation import SpectralInnovation

    rt = runtime(phase.RUNS['lora'])
    with phase.phase_models():
        joint, native, old, contract, reader, _, teacher, old_r17 = cfg.boot(rt)
        del teacher, old_r17
        from experiments.pamf_lora_main.dura_real_gain_scratch import LoRaScratchFusion

        anchor = native.task_model(None, joint_run.DEVICE)
        anchor.core.innovation = SpectralInnovation(phase_aware=True).to(joint_run.DEVICE)
        model = LoRaScratchFusion(anchor).to(joint_run.DEVICE).eval().requires_grad_(False)
        model.load_state_dict(phase.load_checkpoint(PROJECT, 'lora'), strict=True)
        def decisions(raw, fast=False):
            y = formal.restore_lora(model, joint_run.as_complex(raw))
            if fast:
                return formal.lora_formal_reader(joint, reader, y)
            host = np.asarray(y.contiguous().view(torch.float32).tolist(), dtype=np.float32).view(np.complex64)
            return np.asarray(joint.classify_aperture(reader, joint.received_aperture(host, joint_run.DEVICE)), dtype=np.int16)

        src = joint.source_role(Path(old['source_root']), contract, 'U_s')[0][:2]
        if not np.array_equal(decisions(src), decisions(src, True)):
            raise ValueError('Real default-head no-query LoRa path differs')
        print('LORA_PREDICT_NO_QUERY_SMOKE_PASS', flush=True)
        target = Path(rt['native_target_root'])
        joint.target_contract(target)
        rx = 'pluto_2'
        raw = joint.native(target, rx, 2000)[:LORA_PROBE_COUNT]
        meta = read(PROJECT/'runs'/phase.RUNS['lora']/'predictions-frozen.json')
        assert meta['status']=='PREDICTIONS_FROZEN' and rx in meta['receivers'] and meta['target_truth_read'] is False
        formal.prefer_release_imports(Path.cwd())
        torch.cuda.synchronize()
        with ProcessPoolExecutor(max_workers=4, mp_context=multiprocessing.get_context('spawn'),
                initializer=formal._select_channel_code, initargs=(Path.cwd()/'code',)) as pool:
            list(pool.map(abs, range(-8, 0)))  # start the same workers before timing either arm
            results = {}
            for view in LO_VIEWS:
                old_times, new_times = [], []
                for first_fast in (False, True):
                    for fast in (first_fast, not first_fast):
                        t = monotonic()
                        if fast:
                            batches = formal.lora_formal_batches(pool, raw, view, rx)
                        else:
                            observed = raw if view=='clean' else np.stack(list(pool.map(
                                partial(channel_job, view, rx), enumerate(raw), chunksize=16)))
                            batches = (observed[i:i+8] for i in range(0, len(raw), 8))
                        values = np.concatenate([decisions(batch, fast) for batch in batches])
                        elapsed = monotonic()-t
                        with (PROJECT/'runs'/phase.RUNS['lora']/'predictions'/f'{rx}__{view}__fusion.npy').open('rb') as stream:
                            frozen = np.load(stream, allow_pickle=False)[:LORA_PROBE_COUNT]
                        np.testing.assert_array_equal(values, frozen)
                        (new_times if fast else old_times).append(elapsed)
                results[view] = dict(eager=old_times, pipeline=new_times, identical_to_archived=LORA_PROBE_COUNT)
                print('LORA_PREDICT_PARITY_PASS', view, results[view], flush=True)
        write(OUT/'lora-predict.json', dict(status='VERIFIED', receiver=rx,
              cases=results, target_truth_reads=0, prior_exposure=True))


@torch.no_grad()
def wisig_worker(arm, shard, shards):
    from experiments.pamf_lora_main.dura_real_gain_fit import wisig_models
    from importlib import import_module

    joint_run.numerical_policy()
    rt = runtime(phase.RUNS['wisig'])
    with phase.phase_models():
        base, source_ids, old_r17 = wisig_models(PROJECT, rt['frozen_sources'])
        del old_r17
        from experiments.pamf_lora_main.dura_real_gain_scratch import WiSigScratchFusion

        original = import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
        config = read(PROJECT/'releases/20261125-phase1-wisig-native-fir-source-m4-r01-release/runtime.json')
        reader = original.tri.reader_factory(config).eval().requires_grad_(False)
        model = WiSigScratchFusion().to(joint_run.DEVICE).eval().requires_grad_(False)
        model.load_state_dict(phase.load_checkpoint(PROJECT, 'wisig'), strict=True)
        def decisions(batch):
            wave = model(joint_run.as_complex(batch))
            labels = original.classify(reader, wave).argmax(1).to(torch.int16).cpu()
            return np.from_dlpack(labels)

        if decisions(base[source_ids[:2]]).shape != (2,):
            raise ValueError('Real default-head no-query WiSig smoke failed')
        print('WISIG_PREDICT_NO_QUERY_SMOKE_PASS', arm, shard, flush=True)
        archive = PROJECT/'runs'/phase.RUNS['wisig']
        assert read(archive/'predictions-frozen.json')['status']=='PREDICTIONS_FROZEN'
        ref = PROJECT/'runs/20261019-phase1-restoration-formal-frozen-residual-s2026092701-r05/reference'
        assert np.array_equal(np.load(ref/'physical_ids.npy', allow_pickle=False),
                              np.load(archive/'physical_ids.npy', allow_pickle=False))
        run = OUT/arm
        times = {}
        for view in formal.wisig_views(shard, shards):
            source = np.load(ref/f'{view}.npy', mmap_mode='r', allow_pickle=False)[:WISIG_PROBE_COUNT]
            path = run/f'{view}.prediction.npy'
            t = monotonic()
            formal.predict_wisig_view(path, source, decisions, view)
            times[view] = monotonic()-t
            archived = np.load(archive/f'{view}.prediction.npy', mmap_mode='r', allow_pickle=False)[:WISIG_PROBE_COUNT]
            np.testing.assert_array_equal(np.load(path, allow_pickle=False), archived)
            print('WISIG_PREDICT_PARITY_PASS', arm, shard, view, times[view], flush=True)
        write(run/f'shard-{shard}-frozen.json', times)


def run_wisig():
    results = {}
    for arm, gpus in (('one-gpu', (7,)), ('three-gpu', (7, 1, 6))):
        # These fixed cards were registered before reading any observations.
        free = subprocess.check_output(['nvidia-smi','--query-gpu=index,memory.free',
                                       '--format=csv,noheader,nounits'], text=True)
        capacity = {int(i):int(v) for line in free.splitlines() for i,v in [line.split(',')]}
        if any(capacity[gpu] < 8192 for gpu in gpus):
            raise RuntimeError(f'Measured available memory below 8192 MiB for {gpus}')
        root = OUT/arm
        root.mkdir(exist_ok=False)
        started = monotonic()
        procs = []
        for shard,gpu in enumerate(gpus):
            with (root/f'worker-{shard}.log').open('x') as log:
                procs.append(subprocess.Popen([sys.executable,'-u',__file__,'wisig-worker',arm,str(shard),str(len(gpus))],
                              stdout=log,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu))))
        write(root/'workers.json', dict(gpus=gpus,pids=[p.pid for p in procs]))
        rc = [p.wait() for p in procs]
        if any(rc):
            raise RuntimeError(f'WiSig {arm}, worker exit codes {rc}')
        wall = monotonic()-started
        formal.WISIG_COUNT = WISIG_PROBE_COUNT
        formal.freeze_wisig_predictions(root,len(gpus))
        times = read(root/'predictions-frozen.json')['seconds']
        results[arm] = dict(wall_seconds=wall, gpu_compute_makespan=max(
              sum(times[v] for v in formal.wisig_views(shard,len(gpus))) for shard in range(len(gpus))),
              gpus=gpus, seconds=times)
        print('WISIG_PREDICT_MEASURED', arm, results[arm], flush=True)
    write(OUT/'wisig-predict.json', dict(status='VERIFIED', cases=results,
          identical_to_archived=7*WISIG_PROBE_COUNT, per_view=WISIG_PROBE_COUNT, target_truth_reads=0, prior_exposure=True))


if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('mode',choices=['lora','wisig','wisig-worker'])
    p.add_argument('extras',nargs='*')
    args=p.parse_args()
    if args.mode=='lora':
        bench_fit('lora')
        bench_lora()
    elif args.mode=='wisig':
        bench_fit('wisig')
        run_wisig()
    else:
        wisig_worker(args.extras[0],int(args.extras[1]),int(args.extras[2]))

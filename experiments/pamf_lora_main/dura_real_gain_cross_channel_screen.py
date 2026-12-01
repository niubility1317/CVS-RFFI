"""Blind, same-packet screening of the shared restoration over ten disturbance families."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import importlib
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from time import monotonic

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_unified_branch_refit as base
from experiments.pamf_lora_main import dura_real_gain_unified_fingerprint_run as trained
from experiments.pamf_lora_main.dura_real_gain_cross_channel import WIDTH, render_native
from experiments.pamf_lora_main.dura_real_gain_unified_projected_output import ProjectedOutput
from experiments.pamf_restoration.models import complex_iq, pair


RUNS = {'lora':'20261201-phase1-lora-cross-channel-s2026120401-r02',
        'wisig':'20261201-phase1-wisig-cross-channel-s2026120409-r02'}
SEEDS = {'lora':2026120401, 'wisig':2026120409}
COUNTS = {'lora':160, 'wisig':200}
RECEIVERS = {'lora':'rtl_4', 'wisig':'index-7'}
CLASSES = {'lora':10, 'wisig':6}
GPUS = {'lora':5, 'wisig':6}
VIEWS = ('clean', 'practical/practical_low_urban', 'weak_leo/leo_low_elev_weak',
         'legacy_sat/storm_mp', 'sparse_doppler/sparse_wide', 'image_ar/colored_reverse',
         'multipath_burst/impulse_heavy', 'fractional_clock/stress', 'accelerating_doppler/stress',
         'time_selective/stress', 'narrowband/stress')
ARMS = ('candidate','dura','real_gain')
LORA_HISTORY = ('20261128-phase1-lora-balanced-restore-replicate-s2026114377-r01',
                '20261130-phase1-lora-dual-view-real-gain-s2026115467-r01',
                '20261130-phase1-lora-matched-gain-diagnosis-s2026115491-r01')
NAMESPACE = 'target-cross-channel-family-v1'


def panel(rt):
    d = rt['dataset']
    root = Path(rt['project'])/'runs'
    rx,count,seed = RECEIVERS[d],COUNTS[d],SEEDS[d]
    rng = np.random.default_rng(seed)
    if d=='lora':
        histories = [read(root/name/'panel.json') for name in LORA_HISTORY]
        excluded = {row for history in histories for row in history['blind_order_indices']}
        if any(x['receiver']!=rx for x in histories) or len(excluded)!=1800 or not excluded<=set(range(2000)):
            raise ValueError('Expected registered RTL-4 physical exclusions')
        rows = rng.choice(sorted(set(range(2000))-excluded),count,replace=False)
        scope = dict(blind_order_indices=rows.tolist(),excluded_panels=list(LORA_HISTORY))
    else:
        from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE
        from experiments.pamf_lora_main.dura_real_gain_phase_average import receiver_indices

        ids = np.load(root/REFERENCE/'physical_ids.npy',allow_pickle=False)
        previous = read(root/trained.RUNS[d]/'panel.json')
        pool = receiver_indices(ids,trained.WISIG_RX_INDEX)
        eligible = pool[~np.isin(ids[pool],previous['physical_ids'])]
        if previous['receiver']!=rx or len(eligible)!=24000-trained.COUNTS[d]:
            raise ValueError('Expected the unused physical complement on registered WiSig receiver')
        rows = rng.choice(eligible,count,replace=False)
        scope = dict(reference_indices=rows.tolist(),physical_ids=ids[rows].tolist(),excluded_panels=[trained.RUNS[d]])
    return dict(status='FIXED_BEFORE_PREDICTION',dataset=d,receiver=rx,count=count,seed=seed,
                historic_exposure=True,**scope)


def received_batch(packet, key, *, dataset, view, session):
    namespace = 'target' if view==VIEWS[1] else NAMESPACE
    return render_native(packet,dataset,view,key=key,session=session,namespace=namespace)


def render_panel(rt, chosen):
    from experiments.pamf_lora_main.dura_real_gain_crossfit_screen import REFERENCE, _select_channel_code

    dataset = rt['dataset']
    rx = chosen['receiver']
    root = Path(rt['project'])/'runs'
    if dataset=='lora':
        from experiments.pamf_lora_main import w24_joint_pamf as joint

        path = Path(rt['native_target_root'])
        joint.target_contract(path)
        keys = chosen['blind_order_indices']
        clean = joint.native(path,rx,2000)[keys]
        practical = None
    else:
        ref = root/REFERENCE
        rows = np.asarray(chosen['reference_indices'])
        keys = chosen['physical_ids']
        if np.load(ref/'physical_ids.npy',allow_pickle=False)[rows].tolist()!=keys:
            raise ValueError('Physical WiSig panel ordering differs')

        def from_reference(view):
            value = np.load(ref/(view+'.npy'),mmap_mode='r',allow_pickle=False)[rows]
            return (value[:,0]+1j*value[:,1]).astype(np.complex64,copy=False)
        clean = from_reference('clean')
        practical = from_reference('practical_low_urban')
    output = Path(rt['run_root'])/'received.npy'
    with output.open('xb') as f:
        np.save(f,np.zeros((len(VIEWS),len(clean),WIDTH[dataset]),dtype=np.complex64),allow_pickle=False)
    array = np.load(output,mmap_mode='r+',allow_pickle=False)
    array[0] = clean
    # Spawn must import this runner before any checkpoint-provided experiment package.
    sys.path.insert(0,str(Path(rt['release_root']).resolve()))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn'),
                             initializer=_select_channel_code,initargs=(Path(rt['release_root'])/'code',)) as pool:
        for k,view in enumerate(VIEWS[1:],1):
            if k==1 and practical is not None:
                array[k] = practical
            else:
                render = partial(received_batch,dataset=dataset,view=view,session=rx)
                array[k] = np.stack(list(pool.map(render,clean,keys,chunksize=16)))
            print('CROSS_CHANNEL_RECEIVED',dataset,view,len(clean),flush=True)
    array.flush()
    write(Path(rt['run_root'])/'received-frozen.json',dict(status='RECEIVED_FROZEN',views=list(VIEWS),
          count=len(clean),dataset=dataset,target_truth_read=False))


def control_loader(rt, mode):
    dataset = rt['dataset']
    project = Path(rt['project'])
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_lora_probe_action import boot
        from experiments.pamf_lora_main.dura_real_gain_fit import as_complex

        joint,_,old,contract,reader,_,prior,_ = boot(rt)
        source = Path(old['source_root'])
        sample = joint.source_role(source,contract,'U_s')[0][:2]
        if mode=='dura':
            from experiments.pamf_lora_main.w24_residual_pilot import r69_baseline, restore_r69

            reference = r69_baseline(dict(rt,source_root=str(source)),contract,base.DEVICE)

        def predict(raw):
            iq = (np.asarray(restore_r69(raw,*reference,base.DEVICE)[0]) if mode=='dura' else
                  np.from_dlpack(prior.model(as_complex(raw)).contiguous().cpu()))
            return joint.classify_aperture(reader,joint.received_aperture(iq,base.DEVICE))
    else:
        from experiments.pamf_lora_main.dura_real_gain_fit import as_complex, wisig_models
        from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale

        if mode=='dura':
            from experiments.pamf_lora_main.dura_real_gain_wisig_dura_screen import load_dura

            pipeline = load_dura(project)
            source,ids,_ = wisig_models(project,rt['frozen_sources'])

            def restore(y):
                recovered, = pipeline(pair(y))
                return complex_iq(recovered)
        else:
            from experiments.pamf_lora_main.dura_real_gain_wisig_source_groups_target import setup

            source,ids,_,gain,_ = setup(rt)

            def restore(y):
                scale = packet_scale(y)
                return gain(y/scale)*scale
        original = importlib.import_module('experiments.pamf_unrolled_restore.wisig_anchored_window_source')
        cfg = read(project/'releases'/'20261125-phase1-wisig-native-fir-source-m4-r01-release'/'runtime.json')
        teacher = original.tri.reader_factory(cfg).eval().requires_grad_(False)
        sample = source[ids[:2]]

        def predict(raw):
            return np.asarray(original.classify(teacher,restore(as_complex(raw))).argmax(1).tolist(),dtype=np.int16)
    return sample, predict, (mode,)


def candidate_loader(rt):
    dataset = rt['dataset']
    folder = Path(rt['project'])/'runs'/trained.RUNS[dataset]
    proof = read(folder/'fit.json')
    cp = torch.load(folder/'model.pt',map_location=base.DEVICE,weights_only=True)
    if proof!=cp['proof'] or any(proof.get(k)!=v for k,v in trained.expected(dataset).items()):
        raise ValueError('Expected the registered frozen candidate')
    original, source, ids, parent, teacher = base.bind_source(rt)
    model = ProjectedOutput(parent,trained.projected.ANCHORS[dataset]).to(base.DEVICE).eval()
    model.load_state_dict(cp['model'],strict=True)
    sample = original.joint.source_io.packet_arrays(source,ids[:2],dataset)

    def predict(raw):
        y = original.joint.as_complex(raw)
        z = base.native_parts(model,y,dataset,routing=trained.projected.ROUTING)[0]
        value = teacher(torch.cat((z,y)))
        return np.asarray(value.argmax(1).tolist(),dtype=np.int16).reshape(2,len(y))
    return sample,predict,('candidate','direct')


@torch.no_grad()
def worker(rt, arm, *, load_candidate=candidate_loader, observations=None):
    numerical_policy()
    d,root = rt['dataset'],Path(rt['run_root'])
    sample, predict, modes = load_candidate(rt) if arm=='candidate' else control_loader(rt,arm)
    trial = np.asarray(predict(sample)).reshape(len(modes),-1)
    if trial.shape!=(len(modes),2) or not ((trial>=0)&(trial<CLASSES[d])).all():
        raise ValueError('Real frozen default head no-query smoke failed')
    print('CROSS_CHANNEL_REAL_SOURCE_SMOKE',d,arm,flush=True)
    chosen = read(root/'panel.json')
    if arm=='candidate' and observations is None:
        render_panel(rt,chosen)
    observed_root = root if observations is None else Path(observations)
    if observations is not None and read(observed_root/'panel.json')!=chosen:
        raise ValueError('Reused received observations must have the identical frozen physical order')
    receipt = read(observed_root/'received-frozen.json')
    received = np.load(observed_root/'received.npy',mmap_mode='r',allow_pickle=False)
    if receipt['views']!=list(VIEWS) or receipt['dataset']!=d or received.shape!=(len(VIEWS),COUNTS[d],WIDTH[d]):
        raise ValueError('Expected complete immutable received observation matrix')
    predictions = np.empty((len(modes),len(VIEWS),COUNTS[d]),dtype=np.int16)
    batch = 8 if d=='lora' else 64
    started = monotonic()
    for k,view in enumerate(VIEWS):
        blocks = [np.asarray(predict(received[k,i:i+batch])).reshape(len(modes),-1) for i in range(0,COUNTS[d],batch)]
        predictions[:,k] = np.concatenate(blocks,axis=-1)
        print('CROSS_CHANNEL_PREDICTED',d,arm,view,COUNTS[d],flush=True)
    if not ((predictions>=0)&(predictions<CLASSES[d])).all():
        raise ValueError('Missing or invalid cross-channel predictions')
    with (root/f'{arm}.npz').open('xb') as f:
        np.savez(f,**dict(zip(modes,predictions,strict=True)))
    write(root/f'{arm}-frozen.json',dict(status='PREDICTIONS_FROZEN',views=list(VIEWS),modes=list(modes),
                                       count=COUNTS[d],target_truth_read=False,seconds=monotonic()-started))


def dispatch(rt, runtime):
    dataset = rt['dataset']
    root = Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        gpu = GPUS[dataset]
        available = {int(i):int(mib) for i,mib in (row.split(',') for row in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())}
        if available[gpu]<8192:
            raise ValueError('Insufficient GPU capacity for the registered cross-channel screen')
        write(root/'panel.json',panel(rt))
        env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
        for arm in ARMS:
            with (root/f'{arm}.log').open('x',encoding='utf-8') as log:
                args = [sys.executable,'-u','-m',__spec__.name,'predict',str(runtime),arm]
                process = subprocess.Popen(args,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                write(root/'state.json',dict(status='PREDICT',arm=arm,pid=process.pid,gpu=gpu),exclusive=False)
                if process.wait():
                    raise RuntimeError(f'{arm} cross-channel prediction failed')
        write(root/'state.json',dict(status='PREDICTIONS_FROZEN',gpu=gpu),exclusive=False)
    except Exception as exc:
        write(root/'state.json',dict(status='FAILED',error=str(exc)),exclusive=False)
        raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='action',required=True)
    for name in ('dispatch','predict'):
        p = sub.add_parser(name)
        p.add_argument('runtime',type=Path)
        if name=='predict':
            p.add_argument('arm',choices=ARMS)
    pub = sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    pub.add_argument('--dataset',choices=tuple(RUNS),required=True)
    args = parser.parse_args()
    if args.action=='publish':
        dataset = args.dataset
        base.publish(args.repo,args.output,args.context,args.ssh_config,dataset,runner=__spec__.name,
                     runs_by_dataset=RUNS,panel_history=LORA_HISTORY if dataset=='lora' else (trained.RUNS[dataset],),
                     additional_sources=(trained.RUNS[dataset]+'/model.pt',trained.RUNS[dataset]+'/fit.json'))
        return
    rt = read(args.runtime)
    if rt['run_id']!=RUNS[rt['dataset']]:
        raise ValueError('Unexpected ten-family screen run')
    if args.action=='dispatch':
        dispatch(rt,args.runtime)
    else:
        worker(rt,args.arm)


if __name__=='__main__':
    main()

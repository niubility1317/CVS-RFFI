"""Run the fixed joint-failure checkpoint and frozen controls on every formal cell."""

import argparse
from contextlib import contextmanager
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
from time import monotonic, sleep

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.evaluation import handle
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import shared_jointfailure_retrain as train
from experiments.pamf_lora_main import shared_jointfailure_formal as original
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, as_complex, lora_models
from experiments.pamf_lora_main.dura_real_gain_run import free_gpus
from experiments.pamf_lora_main.dura_real_gain_screen import packet_scale
from experiments.pamf_lora_main.shared_practical_urban_run import source_teacher
from experiments.pamf_lora_main.shared_scratch_formal import BASELINE, combine_controls, frozen_classes
from experiments.pamf_lora_main.shared_scaledfrequency_run import SharedScaledFrequencyGain
from experiments.pamf_lora_main.shared_paired_regret import measure


RUN = f'20261201-phase1-shared-jointfailure-retrain-formal-s{train.SEED}-r01'
MODULE = 'experiments.pamf_lora_main.shared_jointfailure_retrain_formal'
PREDICTOR = '20261027-phase1-pamf-repl-shuffled-views-m16-r02'
WISIG_DATA = '20261123-phase1-wisig-r69-paired-main-m6-r01'
LORA_DATA = '20261122-phase1-lora-full-aligned-data-r01-release'
GPU_ORDER = (7, 3, 5, 2, 6, 1, 0, 4)
BATCH = {'lora': 16, 'wisig': 128}
ORIGINAL_BATCH = {'lora': 4, 'wisig': 32}


@contextmanager
def candidate_key(candidate=train.RUN):
    parent = original.PARENT
    original.PARENT = candidate
    try:
        yield
    finally:
        original.PARENT = parent


def registered_receivers():
    from experiments.pamf_lora_main.data import TARGET

    return tuple(TARGET)


def fixed_shards(receivers):
    groups = [('lora', receivers[:8]), ('wisig', ('cross_rx',)),
              ('lora', receivers[8:]), ('wisig', ('cross_both',))]
    return {f'shard-{i}':dict(dataset=ds,members=list(members)) for i,(ds,members) in enumerate(groups)}


def checked_runtime(path):
    rt = read(path)
    if rt.get('run_id') != RUN or Path(rt['run_root']) != Path(rt['project'])/'runs'/RUN:
        raise ValueError('Unexpected registered formal output root')
    return rt


def training_gpus(state):
    busy = set()
    for dataset,pid in state.get('workers',{}).items():
        try:
            cmdline = (Path('/proc')/str(pid)/'cmdline').read_bytes()
        except FileNotFoundError:
            continue
        if train.MODULE.encode() in cmdline and train.RUN.encode() in cmdline:
            busy.add(state['gpus'][dataset])
    return busy


def source_ready(root, dataset):
    try:
        proof = read(root/dataset/'fit.json')
    except (FileNotFoundError,json.JSONDecodeError):
        return False
    if (proof.get('status'),proof.get('run_id'),proof.get('dataset'),proof.get('updates')) != (
            'SOURCE_FROZEN',train.RUN,dataset,train.STEPS):
        raise ValueError('Unexpected source row freeze record')
    return True


def source_candidate(rt, dataset):
    from experiments.pamf_lora_main import shared_scratch_train as source

    project = Path(rt['project'])
    folder = project/'runs'/train.RUN/dataset
    proof = read(folder/'fit.json')
    fixed = dict(status='SOURCE_FROZEN', run_id=train.RUN, dataset=dataset, seed=train.SEED, updates=train.STEPS,
                 source_simulator=train.SIMULATION[dataset], inherited_fusion_weights=False, source_role='U_s',
                 TX_reads=0, V_reads=0, target_reads=0)
    if any(proof.get(key)!=value for key,value in fixed.items()):
        raise ValueError('Expected only the new fixed source fit for the specified dataset')
    saved = torch.load(folder/'gain.pt', map_location=DEVICE, weights_only=True)
    if saved['proof']!=proof:
        raise ValueError('New fit checkpoint and source proof differ')
    source_iq, ids = source.source_data(rt, dataset)
    reader = source_teacher(rt, dataset)
    if dataset=='lora':
        _, _, gain = lora_models(project, waveform_only=True)
        spectral = gain.core.innovation
    else:
        _, _, _, gain = train.base.shared.experts(rt, dataset)
        spectral = gain.spectral_module
    spectral.load_state_dict(torch.load(folder/'real_expert.pt',map_location=DEVICE,weights_only=True),strict=True)
    spectral.eval().requires_grad_(False)
    r17, _, restore_r17 = train.base.load_trainable_r17(project,dataset,train_all_priors=True,prior_cap=.25,train_action=True)
    priors = r17.priors if dataset=='lora' else r17.prior
    estimator = r17.estimator if dataset=='lora' else r17.frozen.estimator
    priors.load_state_dict(torch.load(folder/'prior_all.pt',map_location=DEVICE,weights_only=True),strict=True)
    estimator.load_state_dict(torch.load(folder/'action.pt',map_location=DEVICE,weights_only=True),strict=True)
    r17.eval().requires_grad_(False)
    fusion = SharedScaledFrequencyGain(train.base.shared.WIDTH[dataset],anchor_real=train.base.ANCHOR_REAL[dataset],
                                       correction_cap=.05).to(DEVICE).eval().requires_grad_(False)
    fusion.load_state_dict(saved['weights'],strict=True)

    def restore(packet):
        scale = packet_scale(packet)
        normalized = packet/scale
        real = gain(packet)/scale if dataset=='lora' else gain(normalized)
        physical, action = restore_r17(normalized)
        return scale*fusion(normalized,real,physical,action)

    return source_iq, ids, reader, restore


def validated_batch(sample, decide, dataset):
    expected = np.concatenate([decide(sample[i:i+1]) for i in range(len(sample))])
    for size in (BATCH[dataset], ORIGINAL_BATCH[dataset]):
        order = np.arange(size)%len(sample)
        if np.array_equal(decide(sample[order]), expected[order]):
            return size
    raise ValueError('Expected source-U batched output with the same actual default-head decisions')


def lora_rows(rt, members, decide, batch, source_smoke, *, controls_run=BASELINE):
    from experiments.pamf_lora_main import w24_joint_pamf as joint
    from experiments.pamf_lora_main.shared_practical_urban_run import complex_packet
    from experiments.pamf_lora_main.w24_native_full_channel import fast_renderer

    project, root = Path(rt['project']), Path(rt['run_root'])
    target = project/'releases'/LORA_DATA/'data'/'target'
    with fast_renderer(Path(rt['release_root'])/'code',workers=4) as render:
        source = [complex_packet(z,8192) for z in source_smoke]
        trial = [(z,'practical_low_urban','b200_1',i,'target') for i,z in enumerate(source)]
        baseline = np.stack([joint.channel_job('practical_low_urban','b200_1',item) for item in enumerate(source)])
        if not np.array_equal(render(trial), baseline):
            raise ValueError('Accelerated LoRa observations differ from the registered serial channel')
        print('JOINT_RETRAIN_FORMAL_NO_QUERY_SMOKE lora PASS',flush=True)
        joint.target_contract(target)
        for rx in members:
            folder = root/'lora'/rx
            folder.mkdir()
            raw = joint.native(target,rx,original.LORA_N)
            controls = project/'runs'/controls_run/'lora'/rx
            for view in original.VIEWS:
                obs = raw if view=='clean' else render((z,view,rx,k,'target') for k,z in enumerate(raw))
                values = np.concatenate([decide(obs[i:i+batch]) for i in range(0,len(obs),batch)])
                fixed = np.load(controls/(view+'.npy'),allow_pickle=False)
                original.save_array(folder/(view+'.npy'),combine_controls(fixed,values,original.LORA_N,10))
                print('JOINT_RETRAIN_FORMAL_CELL lora', rx, view, len(values), flush=True)


def wisig_rows(rt, members, decide, batch, *, controls_run=BASELINE):
    project, root = Path(rt['project']), Path(rt['run_root'])
    row = 'predict__main_split-repl-shuffled_time-3view-s2026092701.json'
    config = read(project/'runs'/PREDICTOR/'configs'/row)
    print('JOINT_RETRAIN_FORMAL_NO_QUERY_SMOKE wisig PASS',flush=True)
    for split in members:
        folder = root/'wisig'/split
        folder.mkdir()
        count = original.SPLITS[split]
        controls = project/'runs'/controls_run/'wisig'/split
        manifest, ids, positions = handle(project/'runs'/WISIG_DATA/'full_views'/split,config['classes'])
        if (len(ids)!=count or manifest['channel']!='full/post_sync/noeq'
                or not np.array_equal(ids,np.load(controls/'ids.npy',allow_pickle=False))):
            raise ValueError('Expected exactly the registered same-packet WiSig test contract')
        original.save_array(folder/'ids.npy',ids)
        order = np.arange(count) if positions is None else positions
        for view in original.VIEWS:
            path = Path(manifest['clean_ref']) if view=='clean' else Path(manifest['observations_root'])/(view+'.npy')
            obs = np.load(path,mmap_mode='r',allow_pickle=False)
            if obs.shape[1:]!=(2,256) or obs.dtype!=np.float32:
                raise ValueError('Expected registered WiSig IQ windows')
            values = np.concatenate([decide(obs[order[i:i+batch]]) for i in range(0,count,batch)])
            fixed = np.load(controls/(view+'.npy'),allow_pickle=False)
            original.save_array(folder/(view+'.npy'),combine_controls(fixed,values,count,6))
            print('JOINT_RETRAIN_FORMAL_CELL wisig', split, view, len(values), flush=True)


@torch.no_grad()
def worker(runtime, row):
    rt = checked_runtime(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    recipe = read(root/(row+'.json'))
    dataset, members = recipe['dataset'], recipe['members']
    allowed = registered_receivers() if dataset=='lora' else tuple(original.SPLITS)
    if (dataset not in BATCH or not members or members!=[name for name in allowed if name in members]
            or os.environ.get('CUDA_VISIBLE_DEVICES')!=str(recipe['gpu'])
            or not source_ready(project/'runs'/train.RUN,dataset)):
        raise ValueError('Expected an exact registered shard and its frozen source fit')
    numerical_policy()
    source, ids, reader, restore = source_candidate(rt,dataset)

    def decide(batch):
        return frozen_classes(batch,restore,reader)

    sample = source[np.asarray(ids[:2])]
    batch = validated_batch(sample,decide,dataset)
    print('JOINT_RETRAIN_FORMAL_BATCH',dataset,batch,flush=True)
    # Latency takes just one physical shard per dataset and never accesses target.
    if members[0]==allowed[0]:
        measure(reader,lambda y:(restore(y),),sample,root/f'{dataset}-b1.json')
    if dataset=='lora':
        lora_rows(rt,members,decide,batch,sample)
    else:
        wisig_rows(rt,members,decide,batch)
    write(root/(row+'-complete.json'),dict(recipe,status='SHARD_FROZEN',batch=batch,
                                            peak_cuda_bytes=torch.cuda.max_memory_allocated(),truth_read=False))


def complete(root, project, receivers, *, candidate=train.RUN):
    write(root/'lora'/'complete.json',dict(status='PREDICTIONS_FROZEN',receivers=list(receivers),
        count_per_receiver=original.LORA_N,views=list(original.VIEWS),modes=list(original.modes_for('lora')),
        truth_read=False,candidate=candidate,
        unavailable_exact_checkpoint_reference=['original fixed DURA v1 under LoRa contract']))
    write(root/'wisig'/'complete.json',dict(status='PREDICTIONS_FROZEN',splits=original.SPLITS,
        views=list(original.VIEWS),modes=list(original.modes_for('wisig')),truth_read=False,candidate=candidate))
    with candidate_key(candidate):
        original.verify_complete(root,project)


def dispatch(runtime):
    rt = checked_runtime(runtime)
    root, project = Path(rt['run_root']), Path(rt['project'])
    root.mkdir(exist_ok=False)
    started = monotonic()
    state = dict(run_id=RUN,source_run=train.RUN,controls_from=BASELINE,target_truth_read=False)

    def record(status,**details):
        write(root/'state.json',dict(state,status=status,**details),exclusive=False)

    try:
        receivers = registered_receivers()
        pending = fixed_shards(receivers)
        source = project/'runs'/train.RUN
        for ds in BATCH:
            (root/ds).mkdir()
        active,plan,done,failures = {},{},{},{}
        prediction_started = None
        record('WAIT_SOURCE_FROZEN')
        while pending or active:
            try:
                marker = read(source/'state.json')
            except (FileNotFoundError,json.JSONDecodeError):
                sleep(5)
                continue
            if marker['status'] not in ('RUNNING','SOURCE_FROZEN'):
                raise RuntimeError(f'Source training stopped before both frozen rows: {marker}')
            for row,process in list(active.items()):
                if (code:=process.poll()) is None:
                    continue
                del active[row]
                if code:
                    failures[row] = code
                else:
                    done[row] = read(root/(row+'-complete.json'))
            if failures and not active:
                break
            ready = {ds for ds in BATCH if source_ready(source,ds)}
            busy = training_gpus(marker) | {plan[row]['gpu'] for row in active}
            free = set(free_gpus())-busy if ready and pending and not failures else set()
            for row,shard in list(pending.items()):
                gpu = next((device for device in GPU_ORDER if device in free),None)
                if gpu is None or shard['dataset'] not in ready:
                    continue
                if prediction_started is None:
                    baseline = project/'runs'/BASELINE
                    archive = read(baseline/'state.json')
                    if archive.get('status')!='ALL_FORMAL_PREDICTIONS_FROZEN' or archive.get('target_truth_read') is not False:
                        raise ValueError('Expected prior truth-blind fully matching controls')
                    original.verify_complete(baseline,project)
                    prediction_started = monotonic()
                spec = dict(shard,gpu=gpu)
                write(root/(row+'.json'),spec)
                env = dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',
                           OPENBLAS_NUM_THREADS='1',MKL_NUM_THREADS='2')
                with (root/(row+'.log')).open('x',encoding='utf-8') as log:
                    cmd = [rt['python'],'-u','-m',MODULE,'worker',str(runtime),row]
                    active[row] = subprocess.Popen(cmd,env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
                plan[row] = spec
                free.remove(gpu)
                del pending[row]
            record('PREDICTING' if active else 'WAIT_SOURCE_OR_GPU',pending=list(pending),completed=list(done),
                   gpus={row:plan[row]['gpu'] for row in active},workers={row:p.pid for row,p in active.items()},
                   shards=plan,failures=failures)
            if pending or active:
                sleep(10)
        if failures:
            raise RuntimeError(f'Failed prediction shards: {failures}')
        if marker['status']!='SOURCE_FROZEN' or set(done)!=set(fixed_shards(receivers)):
            raise ValueError('Expected both source freezes and the whole prediction matrix')
        for row,proof in done.items():
            spec = plan[row]
            if (any(proof.get(key)!=value for key,value in spec.items()) or
                    proof.get('status')!='SHARD_FROZEN' or proof.get('truth_read') is not False):
                raise ValueError(f'Missing frozen shard {row}')
        complete(root,project,receivers)
        record('ALL_FORMAL_PREDICTIONS_FROZEN',datasets=list(BATCH),views=list(original.VIEWS),
               shards=plan,seconds=monotonic()-started,prediction_seconds=monotonic()-prediction_started)
    except Exception as error:
        record('FAILED',error=str(error))
        raise


def publish(repo,output,context,ssh_config):
    from experiments.pamf_lora_main.publish import release, release_commit

    saved = read(context)
    rt = {key:saved[key] for key in ('project','python','frozen_sources')}
    project = PurePosixPath(rt['project'])
    releases,runs = project/'releases',project/'runs'
    rt.update(run_id=RUN,runner=MODULE,code_commit=release_commit(repo),
        release_root=str(releases/f'{RUN}-release'),run_root=str(runs/RUN),
        external_releases=[str(runs/name) for name in (*train.ANCESTORS,train.RUN,BASELINE,WISIG_DATA,PREDICTOR)]
                          +[str(releases/name) for name in (LORA_DATA,train.base.REFERENCE)])
    release(repo,output,rt,ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


def score(side,**kwargs):
    if os.environ.get('CUDA_VISIBLE_DEVICES')!='':
        raise ValueError('Expected independent CPU-only truth-side scoring')
    from experiments.pamf_lora_main import shared_jointfailure_formal_score as scorer

    if read(kwargs['root']/'state.json').get('run_id')!=RUN:
        raise ValueError('Wrong formal prediction root')
    with candidate_key():
        (scorer.score_lora if side=='lora' else scorer.score_wisig)(**kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    cmds = parser.add_subparsers(dest='command',required=True)
    cmds.add_parser('dispatch').add_argument('runtime',type=Path)
    child = cmds.add_parser('worker')
    child.add_argument('runtime',type=Path)
    child.add_argument('row',choices=tuple(f'shard-{i}' for i in range(4)))
    launch = cmds.add_parser('publish')
    for opt in ('repo','output','context','ssh-config'):
        launch.add_argument('--'+opt,type=Path,required=True)
    for name,ref in (('lora','dataset'),('wisig','project')):
        scorer = cmds.add_parser(name)
        for opt in ('root',ref,'exposure-file','output'):
            scorer.add_argument('--'+opt,type=Path,required=True)
    args = vars(parser.parse_args())
    command = args.pop('command')
    # The LoRa scorer takes a path named dataset in its existing interface.
    if command in ('lora','wisig'):
        score(command,**args)
    else:
        {'dispatch':dispatch,'worker':worker,'publish':publish}[command](**args)


if __name__=='__main__':
    main()

"""Measure packed training and faster prediction on the same legal source IQ."""

import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import multiprocessing
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys
from time import perf_counter

import numpy as np
import torch

from experiments.cric_dura_comparison.bootstrap import numerical_policy
from experiments.cric_dura_comparison.io import read, write
from experiments.pamf_lora_main import dura_real_gain_crossfit_screen as screen
from experiments.pamf_lora_main import dura_real_gain_cue_fit as cue
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_cue import PhaseResolvedRealGain
from experiments.pamf_lora_main.dura_real_gain_packet_batches import packet_batches


RUN = '20261130-phase1-cue-training-prediction-speed-s2026115337-r02'
REUSE_RUN = '20261130-phase1-lora-cg-reuse-speed-s2026115345-r01'
PIPELINE_RUN = '20261130-phase1-fusion-pipeline-speed-s2026115401-r01'
PIPELINE_LORA_RETRY = PIPELINE_RUN.removesuffix('r01')+'r02'
GPU = {'lora':7,'wisig':1}
PIPELINE_GPU = {'lora':7,'wisig':2}
REUSE_GPU = 6
INFERENCE_ROWS = 256
REPEATS = 8


def compare(action):
    elapsed,peak = {'old':[],'new':[]}, {'old':0,'new':0}
    for trial in range(REPEATS+2):
        for name in (('old','new') if trial%2==0 else ('new','old')):
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            action(name=='new')
            torch.cuda.synchronize()
            if trial>=2:
                elapsed[name].append(1000.*(perf_counter()-start))
                peak[name] = max(peak[name],torch.cuda.max_memory_allocated())
    mid = {k:float(np.median(v)) for k,v in elapsed.items()}
    return dict(median_ms=mid,p95_ms={k:float(np.quantile(v,.95)) for k,v in elapsed.items()},
                peak_allocated_bytes=peak,speedup=mid['old']/mid['new'])


def training(rt, dataset, checkpoint, *, reuse=False):
    rng = np.random.default_rng(cue.SEEDS[dataset]+13)
    bind = cue.lora_fit_paths if dataset=='lora' else cue.wisig_fit_paths
    physical,anchor,_,batch,aperture,reader,_,_,_ = bind(dict(rt,dataset=dataset),rng,smoke=True)
    physical.load_state_dict(checkpoint['physical'],strict=True)
    gain = PhaseResolvedRealGain().to(DEVICE)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    clean,observed = batch(6)

    def update(packed):
        physical.zero_grad(set_to_none=True)
        gain.zero_grad(set_to_none=True)
        loss = cue.source_loss(gain,physical,anchor,clean,observed,aperture,reader,dataset=dataset,packed=packed,
                               reuse_solver=reuse and packed)
        loss.backward()
        return loss.detach()

    a = update(False)
    parameters = [p for p in (*physical.parameters(),*gain.parameters()) if p.requires_grad]
    old = [(p,p.grad.detach().clone()) for p in parameters if p.grad is not None]
    b = update(True)
    torch.testing.assert_close(a,b,rtol=2e-3,atol=1e-6)
    if any(p.grad is None for p,_ in old) or sum(p.grad is not None for p in parameters)!=len(old):
        raise ValueError('Packed training changed the gradient support')
    difference = sum((p.grad.detach()-g).square().sum() for p,g in old)
    magnitude = sum(g.square().sum() for _,g in old)
    relative = float((difference / magnitude.clamp_min(1e-20)).sqrt())
    if relative>2e-3 or (reader is not None and any(p.grad is not None for p in reader.parameters())):
        raise ValueError(f'Packed training gradient parity failed with relative error {relative}')
    del old
    return dict(**compare(update),relative_gradient_l2=relative,loss=[float(a),float(b)],pairs=len(clean))


@torch.no_grad()
def prediction(rt,dataset,checkpoint, *, reuse=False):
    if dataset=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
        from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

        joint,_,old,contract,f,tracker,prior,physical = boot(rt)
        source = joint.source_role(Path(old['source_root']),contract,'U_s')[0]
        allowed = np.arange(len(source))
        anchor=prior.model
        classify = (lora_classifier(joint,f),lora_classifier(joint,f,tracker))
        old_batch=8
    else:
        from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

        source,allowed,anchor,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
        classify = (reader,reader)
        old_batch=64
    physical.load_state_dict(checkpoint['physical'],strict=True)
    physical.eval().requires_grad_(False)
    model=PhaseResolvedRealGain().to(DEVICE).eval().requires_grad_(False)
    model.load_state_dict(checkpoint['gain'],strict=True)
    rng=np.random.default_rng(cue.SEEDS[dataset]+17)
    records=as_complex(source[rng.choice(allowed,INFERENCE_ROWS,replace=False)])
    generator=torch.Generator(device=DEVICE).manual_seed(cue.SEEDS[dataset]+19)
    noise=torch.randn(records[1::2].shape,device=DEVICE,dtype=records.dtype,generator=generator)
    records[1::2] += .25*records[1::2].abs().square().mean(-1,keepdim=True).sqrt()*noise
    if dataset=='lora':
        raw = np.asarray(records.cpu().view(torch.float32).tolist(),dtype=np.float32).view(np.complex64)
    else:
        from experiments.pamf_restoration.models import pair

        raw = np.asarray(pair(records).cpu().tolist(),dtype=np.float32)

    def recover(iq):
        return anchor(iq),physical(iq),None

    def recover_reused(iq):
        return anchor(iq),cue.lora_reused_solve(physical,iq),None

    def gain(base,received,proposal,action,*,block):
        return model(base,received,proposal)

    def run(faster):
        batch=cue.PREDICT_BATCH[dataset] if faster else old_batch
        reader=classify[int(faster)]
        restore = recover_reused if faster and reuse else recover
        parts = [screen.decisions(raw[i:i+batch],reader,restore,1024 if dataset=='lora' else 32,transform=gain)
                 for i in range(0,len(raw),batch)]
        return tuple(np.concatenate(x) for x in zip(*parts,strict=True))

    old,new = run(False),run(True)
    if not all(np.array_equal(x,y) for x,y in zip(old[:2],new[:2],strict=True)):
        raise ValueError('Packed inference must preserve all source no-query classifications')
    dose_difference = float(np.abs(old[2]-new[2]).max())
    if dose_difference>1e-4:
        raise ValueError(f'Packed inference changed bounded correction dose by {dose_difference}')
    return dict(**compare(run),identical_predictions=INFERENCE_ROWS,
                identical_anchor_predictions=INFERENCE_ROWS,max_dose_abs_delta=dose_difference,
                old_batch=old_batch,new_batch=cue.PREDICT_BATCH[dataset])


def likelihood_model(physical, checkpoint, dataset):
    physical.load_state_dict(checkpoint['physical'],strict=True)
    gain = cue.likelihood.SpectralPrecision(anchored=dataset=='lora').to(DEVICE)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    return gain


@torch.no_grad()
def lora_pipeline(rt, checkpoint):
    from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_paths
    from experiments.pamf_lora_main.w24_native_full import native_full_view

    _,_,source,allowed,anchor,physical,reader = lora_paths(rt,load_reader=True,tensor_frontend=True)
    physical.eval().requires_grad_(False)
    gain = likelihood_model(physical,checkpoint,'lora').eval().requires_grad_(False)
    order = np.random.default_rng(2026115401).choice(allowed,INFERENCE_ROWS+3,replace=False)
    renderer = partial(source_test_view,native_full_view)
    batch = cue.PREDICT_BATCH['lora']

    def decide(raw):
        received = as_complex(raw)
        proposal,fraction = cue.likelihood.posterior(physical,gain,received,'lora')
        return reader(cue.likelihood.precision_output(anchor(received),proposal,fraction)[0])

    sys.path.insert(0,str(Path(rt['release_root']).resolve()))
    with ProcessPoolExecutor(max_workers=4,mp_context=multiprocessing.get_context('spawn')) as pool:
        def serial_views():
            return np.stack(list(pool.map(renderer,((int(i),source[i]) for i in order),chunksize=16)))

        def pipelined_views():
            return packet_batches(pool,source,order,batch,renderer)

        def run(stream):
            if stream:
                batches = pipelined_views()
            else:
                views = serial_views()
                batches = (views[i:i+batch] for i in range(0,len(views),batch))
            return np.concatenate([decide(raw) for raw in batches])

        if not np.array_equal(serial_views(),np.concatenate(list(pipelined_views()))):
            raise ValueError('Streaming must preserve every byte of the same rendered source observations')
        if not np.array_equal(run(False),run(True)):
            raise ValueError('Streaming must preserve every frozen source decision in the same order')
        stats = compare(run)
    return dict(**stats,prediction_rows=len(order),identical_IQ_rows=len(order),identical_decisions=len(order),
                cpu_workers=4,gpu_batch=batch,includes_channel_generation=True)


def source_test_view(native_full_view,item):
    index,raw = item
    return native_full_view(raw,'practical_low_urban','source-throughput',index,'source-throughput')


def wisig_cached_fit(rt,checkpoint):
    physical,anchor,_,batch,aperture,reader,_,_,_ = cue.wisig_fit_paths(
        dict(rt,dataset='wisig',run_id=cue.PRECISION_RUNS['wisig']),np.random.default_rng(2026115401),smoke=True)
    gain = likelihood_model(physical,checkpoint,'wisig')
    clean,observed = batch(1)
    cache = cue.source_anchor_cache(anchor,clean)
    rows = torch.arange(len(clean),device=DEVICE)
    cache(rows,clean,observed,populate=True)
    reorder = torch.as_tensor([*range(1,len(clean)),0],device=DEVICE)
    clean,observed = clean[reorder],observed[reorder]
    eager = anchor(torch.cat((observed,clean))).chunk(2)
    cached = cache(reorder,clean,observed,populate=False)
    for a,b in zip(eager,cached,strict=True):
        torch.testing.assert_close(a,b,rtol=1e-6,atol=1e-7)

    def update(reuse, *, populate=False):
        physical.zero_grad(set_to_none=True)
        gain.zero_grad(set_to_none=True)
        base = cache(reorder,clean,observed,populate=populate) if reuse else None
        loss = cue.likelihood_loss(gain,physical,anchor,clean,observed,aperture,reader,dataset='wisig',source_bases=base)
        loss.backward()
        return loss.detach()

    old_loss = update(False)
    parameters = [p for p in (*physical.parameters(),*gain.parameters()) if p.grad is not None]
    eager_grad = [p.grad.detach().clone() for p in parameters]
    cached_loss = update(True)
    torch.testing.assert_close(old_loss,cached_loss,rtol=1e-6,atol=1e-7)
    magnitude = sum(g.square().sum() for g in eager_grad)
    delta = sum((p.grad-g).square().sum() for p,g in zip(parameters,eager_grad,strict=True))
    relative = float((delta/magnitude.clamp_min(1e-20)).sqrt())
    if relative>1e-5:
        raise ValueError(f'Reusing unchanged source R17 estimates changed gradients: {relative}')
    return dict(reused=compare(update),first_visit=compare(lambda reuse:update(reuse,populate=True)),
                relative_gradient_l2=relative,loss=[float(old_loss),float(cached_loss)],pairs=len(clean))


@torch.no_grad()
def wisig_candidate_only(rt,checkpoint):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    gain = likelihood_model(physical,checkpoint,'wisig').eval().requires_grad_(False)
    raw = as_complex(source[np.random.default_rng(2026115401).choice(allowed,INFERENCE_ROWS,replace=False)])
    rng = torch.Generator(device=DEVICE).manual_seed(2026115403)
    raw[1::2] += .25*raw[1::2].abs().square().mean(-1,keepdim=True).sqrt()*torch.randn(
        raw[1::2].shape,device=DEVICE,dtype=raw.dtype,generator=rng)

    def run(candidate_only):
        if not candidate_only:
            base = anchor(raw)
        posterior,fraction = cue.likelihood.posterior(physical,gain,raw,'wisig')
        if candidate_only:
            return reader(posterior)
        assert fraction is None
        reader(base)
        return reader(cue.likelihood.precision_output(base,posterior,fraction)[0])

    if not np.array_equal(run(False),run(True)):
        raise ValueError('Candidate-only inference must produce identical default-head predictions')
    return dict(**compare(run),identical_decisions=len(raw),anchor_diagnostic_skipped=True)


def benchmark(rt,dataset):
    numerical_policy()
    project,root=Path(rt['project']),Path(rt['run_root'])
    pipeline = rt['run_id'] in (PIPELINE_RUN,PIPELINE_LORA_RETRY)
    parent = (cue.PRECISION_RUNS if pipeline else cue.RUNS)[dataset]
    checkpoint=torch.load(project/'runs'/parent/'model.pt',weights_only=True,map_location=DEVICE)
    proof=checkpoint['proof']
    if (proof['status'],proof['dataset'],proof['steps'],proof['target_reads'])!=('SOURCE_FROZEN',dataset,cue.STEPS,0):
        raise ValueError('Expected actual frozen source cue checkpoint')
    if pipeline:
        if proof.get('gain_model')!='observation_spectral_likelihood':
            raise ValueError('Expected the frozen source spectral likelihood')
        print('SOURCE_NO_QUERY_TIMING',dataset,parent,flush=True)
        train = wisig_cached_fit(rt,checkpoint) if dataset=='wisig' else None
        test = wisig_candidate_only(rt,checkpoint) if dataset=='wisig' else lora_pipeline(rt,checkpoint)
        write(root/(dataset+'.json'),dict(dataset=dataset,gpu=PIPELINE_GPU[dataset],source_only=True,target_reads=0,
              weights=parent,trials=REPEATS,training=train,prediction=test))
        print('PIPELINE_BENCHMARKED',dataset,flush=True)
        return
    reuse = rt['run_id']==REUSE_RUN
    train=training(rt,dataset,checkpoint,reuse=reuse)
    print('TRAINING_SPEED',dataset,train,flush=True)
    test=prediction(rt,dataset,checkpoint,reuse=reuse)
    print('PREDICTION_SPEED',dataset,test,flush=True)
    write(root/(dataset+'.json'),dict(dataset=dataset,gpu=REUSE_GPU if reuse else GPU[dataset],source_only=True,target_reads=0,
          reused_cg_innovation=reuse,
          weights=cue.RUNS[dataset],trials=REPEATS,training=train,prediction=test))


def dispatch(runtime):
    rt=read(runtime)
    if rt['run_id'] not in (RUN,REUSE_RUN,PIPELINE_RUN,PIPELINE_LORA_RETRY):
        raise ValueError('Unexpected performance benchmark run')
    devices = {RUN:GPU,REUSE_RUN:{'lora':REUSE_GPU},PIPELINE_RUN:PIPELINE_GPU,
               PIPELINE_LORA_RETRY:{'lora':PIPELINE_GPU['lora']}}[rt['run_id']]
    root=Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free=dict(x.replace(' ','').split(',') for x in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())
        if any(int(free[str(gpu)])<8192 for gpu in devices.values()):
            raise RuntimeError('Insufficient memory for registered speed benchmark')
        workers={}
        for name,gpu in devices.items():
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
            with (root/(name+'.log')).open('x',encoding='utf8') as log:
                workers[name]=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'bench',str(runtime),name],
                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='BENCH',pids={d:w.pid for d,w in workers.items()},gpus=devices))
        codes={k:w.wait() for k,w in workers.items()}
        if any(codes.values()):
            raise RuntimeError(f'Source performance worker failed: {codes}')
        write(root/'state.json',dict(status='BENCHMARKED'),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def publish(repo,output,context,ssh_config,reuse_solver=False,pipeline=None):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN
    from experiments.pamf_lora_main.publish import release,release_commit

    data=read(context)
    rt={k:data[k] for k in ('project','python','frozen_sources')}
    p=PurePosixPath(rt['project'])
    runs,releases=p/'runs',p/'releases'
    parents = cue.PRECISION_RUNS if pipeline else cue.RUNS
    external=[runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
              releases/f'{TRAIN_RUN}-release',runs/parents['lora']/'model.pt']
    if not reuse_solver and pipeline!='lora':
        external.extend([*source_paths(p)[1:],runs/parents['wisig']/'model.pt'])
    run = PIPELINE_LORA_RETRY if pipeline=='lora' else (PIPELINE_RUN if pipeline else (REUSE_RUN if reuse_solver else RUN))
    rt.update(run_id=run,runner=__spec__.name,code_commit=release_commit(repo),
        release_root=str(releases/f'{run}-release'),run_root=str(runs/run),
        external_releases=list(map(str,external)))
    release(repo,output,rt,ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('dispatch').add_argument('runtime',type=Path)
    bench=sub.add_parser('bench')
    bench.add_argument('runtime',type=Path)
    bench.add_argument('dataset',choices=tuple(GPU))
    pub=sub.add_parser('publish')
    for k in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+k,type=Path,required=True)
    mode = pub.add_mutually_exclusive_group()
    mode.add_argument('--reuse-solver',action='store_true')
    mode.add_argument('--pipeline',nargs='?',const='both',choices=('both','lora'))
    args=parser.parse_args()
    if args.action=='publish':
        fields=vars(args).copy()
        del fields['action']
        publish(**fields)
    elif args.action=='dispatch':
        dispatch(args.runtime)
    else:
        benchmark(read(args.runtime),args.dataset)

"""Time exact training and prediction reuse with the archived first-increment experiment."""

import argparse
from copy import deepcopy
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
from experiments.pamf_lora_main import dura_real_gain_first_increment as method
from experiments.pamf_lora_main import dura_real_gain_native_conditioning_run as frozen
from experiments.pamf_lora_main.dura_real_gain_cue_speed import compare
from experiments.pamf_lora_main.dura_real_gain_fit import DEVICE, LORA_ACTION, LORA_GAIN, as_complex
from experiments.pamf_lora_main.dura_real_gain_native_conditioning import ConditionedRealGain
from experiments.pamf_lora_main.dura_real_gain_paired_run import GPU


RUN = '20261130-phase1-first-increment-throughput-s2026115567-r01'
CHANNEL_RUN = '20261130-phase1-lora-full-channel-throughput-s2026115579-r01'


def gradient_timing(objective, modules):
    params = tuple(p for module in modules for p in module.parameters() if p.requires_grad)

    def backward(faster):
        for module in modules:
            module.zero_grad(set_to_none=True)
        loss = objective(faster)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1., error_if_nonfinite=True)
        return loss.detach()

    old = backward(False)
    gradients = [p.grad.detach().clone() for p in params]
    new = backward(True)
    torch.testing.assert_close(old, new, rtol=2e-4, atol=5e-7)
    delta = sum((p.grad-g).square().sum() for p,g in zip(params,gradients,strict=True))
    baseline = sum(g.square().sum() for g in gradients)
    relative = float((delta/baseline.clamp_min(1e-20)).sqrt())
    if relative > 2e-3:
        raise ValueError(f'Cached source objective changed its gradient by {relative}')
    del gradients
    return dict(**compare(backward), loss=[float(old),float(new)], relative_gradient_l2=relative)


def model_weights(model, checkpoint):
    learned = deepcopy(model).requires_grad_(True).eval()
    learned.load_state_dict(checkpoint['student'], strict=True)
    return learned


def lora_training(rt, checkpoint, gain):
    seed = frozen.CARRY_SEEDS['lora']
    physical,legacy,_,batch,aperture,reader,_,count,domains = cue.lora_fit_paths(
        rt, np.random.default_rng(seed), smoke=False, unique_per_rx=method.STEPS, strong_seed=seed)
    physical.eval().requires_grad_(False)
    learned = model_weights(physical.priors[0],checkpoint)
    clean,observed = batch(1)
    torch.cuda.synchronize()
    started = perf_counter()
    cache = method.lora_reference_cache(batch,aperture,reader,method.STEPS,domains)
    torch.cuda.synchronize()
    fill = perf_counter()-started
    cached = tuple(t[0] for t in cache)
    torch.testing.assert_close(batch(np.array([1]),clean_only=True),clean,rtol=0.,atol=0.)
    print('LORA_SOURCE_CACHE', count, fill, flush=True)

    def objective(faster):
        return method.lora_objective(legacy,physical,learned,gain,clean,observed,aperture,reader,
                                     reference=cached if faster else None)

    return dict(**gradient_timing(objective,(learned,gain)), source_count=count, cache_seconds=fill)


def wisig_training(rt, checkpoint, gain):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,anchor,physical,_ = wisig_paths(rt,uncompressed_anchor=True)
    model = physical.r17.eval().requires_grad_(False)
    learned = model_weights(model.prior[0],checkpoint)
    seed = frozen.CARRY_SEEDS['wisig']
    kwargs = dict(count=method.WISIG_PER_DOMAIN, namespace=method.WISIG_NAMESPACE)
    render_time = {}
    for name, parallel in (('old',False),('new',True)):
        started = perf_counter()
        clean,observed,groups = cue.wisig_routed_source(rt,source,allowed,np.random.default_rng(seed),
                                                        parallel=parallel,**kwargs)
        torch.cuda.synchronize()
        render_time[name] = perf_counter()-started
        if not parallel:
            reference = clean,observed
        else:
            torch.testing.assert_close(clean,reference[0],rtol=0.,atol=0.)
            torch.testing.assert_close(observed,reference[1],rtol=0.,atol=0.)
        print('WISIG_SOURCE_RENDER', name, len(clean), render_time[name], flush=True)
    del reference
    started = perf_counter()
    select = method.wisig_state_cache(model,torch.cat((observed,clean)))
    torch.cuda.synchronize()
    fill = perf_counter()-started
    rows = torch.arange(groups,device=DEVICE)*method.WISIG_PER_DOMAIN
    clean_batch = clean.index_select(0,rows)
    batch = torch.cat((observed.index_select(0,rows),clean_batch))
    expected = anchor(batch)
    keys = torch.cat((rows,rows+len(clean)))

    def objective(faster):
        state = select(keys) if faster else method.wisig_context(model,batch)
        features,(first,_) = method.wisig_features(state,learned,anchor=expected)
        return method.wisig_objective(gain,features,first,clean_batch,expected[groups:])

    return dict(**gradient_timing(objective,(learned,gain)), source_count=len(clean), cache_seconds=fill,
                render_seconds=render_time, bitwise_identical_rendered_rows=len(clean))


def prediction_paths(rt, checkpoint, gain):
    if rt['dataset']=='lora':
        from experiments.pamf_lora_main.dura_real_gain_paired_lora import lora_classifier
        from experiments.pamf_lora_main.dura_real_gain_r17_fit import boot

        joint,_,context,contract,reader,tracker,legacy,physical = boot(rt)
        source = joint.source_role(Path(context['source_root']),contract,'U_s')[0]
        reader = lora_classifier(joint,reader,tracker)
        learned = model_weights(physical.priors[0],checkpoint).requires_grad_(False)

        def predict(raw, faster):
            wave = as_complex(raw)
            features,_ = method.lora_features(legacy.model,physical,learned,wave)
            anchor, candidate = features[0], gain(*features)
            if faster:
                return method.lora_prediction_arms(reader,candidate,anchor)
            return np.stack((reader(candidate),reader(anchor)))

        return joint, source[:16], predict

    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import wisig_paths

    source,allowed,original,physical,reader = wisig_paths(rt,load_reader=True,uncompressed_anchor=True)
    model = physical.r17.eval().requires_grad_(False)
    learned = model_weights(model.prior[0],checkpoint).requires_grad_(False)

    def predict(raw, faster):
        wave = as_complex(raw)
        base = None if faster else original(wave)
        state = method.wisig_context(model,wave)
        if faster:
            base = method.wisig_original_from_context(model,wave,state)
        features,(new,old) = method.wisig_features(state,learned,anchor=base)
        return np.stack((reader(gain(*features)),reader(base),reader(new),reader(old)))

    torch.testing.assert_close(method.wisig_original_from_context(model,as_complex(source[allowed[:32]]),
                                  method.wisig_context(model,as_complex(source[allowed[:32]]))),
                               original(as_complex(source[allowed[:32]])),rtol=0.,atol=0.)
    return None, source[allowed[:32]], predict


@torch.no_grad()
def prediction(rt, parent, checkpoint, gain, *, channel=False):
    dataset=rt['dataset']
    joint,source,decide = prediction_paths(rt,checkpoint,gain)
    if not np.array_equal(decide(source,False),decide(source,True)):
        raise ValueError('Real frozen weights changed source no-query decisions')
    print('SOURCE_NO_QUERY_SMOKE_PASS',dataset,flush=True)
    panel,archived = screen.frozen(parent,dataset,receivers=frozen.CARRY_RX,
                                     counts=frozen.CARRY_COUNTS,seeds=frozen.CARRY_SEEDS)
    batch=cue.PREDICT_BATCH[dataset]
    names=('', 'anchor_') if dataset=='lora' else ('','anchor_','trained_map1_','original_map1_')
    elapsed,wall,view_seconds={},{},{}
    earlier={}
    for role, faster in (('old',False),('new',True)):
        tick=perf_counter()
        views = (screen.lora_observations(rt,panel,joint,batch_size=batch,fast=channel and faster) if dataset=='lora' else
                 ((view,(raw[i:i+batch] for i in range(0,len(raw),batch)))
                  for view,raw in screen.wisig_observations(rt,panel)))
        elapsed[role],view_seconds[role]={},{}
        for view,batches in views:
            infer,labels=0.,[]
            rendered=[]
            view_start=perf_counter()
            for raw in batches:
                start=perf_counter()
                labels.append(decide(raw,faster or channel))
                infer+=perf_counter()-start
                if channel:
                    rendered.append(raw)
            view_seconds[role][view]=perf_counter()-view_start
            if channel:
                rendered=np.concatenate(rendered)
                if not faster:
                    earlier[view]=rendered
                elif not np.array_equal(earlier[view].view(np.uint8),rendered.view(np.uint8)):
                    raise ValueError(f'{view}: compiled channel changed the archived receive IQ')
            data=np.concatenate(labels,axis=1)
            reference=np.stack([archived[prefix+view] for prefix in names])
            if not np.array_equal(data,reference):
                raise ValueError(f'{role} {view}: {(data!=reference).sum()} changed archived classifications')
            elapsed[role][view]=infer
            print('ARCHIVED_SCREEN_DECISIONS_EXACT',dataset,role,view,data.size,infer,flush=True)
        wall[role]=perf_counter()-tick
    return dict(inference_seconds=elapsed,end_to_end_seconds=wall, views=list(screen.VIEWS),
                identical_predictions=len(names)*panel['count']*len(screen.VIEWS),receiver=panel['receiver'],
                identical_rendered_IQ=panel['count']*len(screen.VIEWS) if channel else None,
                view_seconds=view_seconds)


def benchmark(rt,dataset):
    numerical_policy()
    rt=dict(rt,dataset=dataset)
    parent=Path(rt['project'])/'runs'/frozen.CARRY_RUNS[dataset]
    checkpoint=torch.load(parent/'model.pt',weights_only=True,map_location=DEVICE)
    proof=checkpoint['proof']
    if proof!=read(parent/'fit.json') or any(proof.get(k)!=v for k,v in
               frozen.proof_fields(dataset,first_increment=True).items()):
        raise ValueError('Expected the archived source-only first-increment checkpoint')
    gain=ConditionedRealGain().to(DEVICE)
    gain.load_state_dict(checkpoint['gain'],strict=True)
    channel=rt['run_id']==CHANNEL_RUN
    train=None if channel else (lora_training(rt,checkpoint,gain) if dataset=='lora' else wisig_training(rt,checkpoint,gain))
    retired_peak=torch.cuda.max_memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    test=prediction(rt,parent,checkpoint,gain.eval().requires_grad_(False),channel=channel)
    write(Path(rt['run_root'])/(dataset+'.json'),dict(dataset=dataset,checkpoint=frozen.CARRY_RUNS[dataset],
          training=train,prediction=test,target_fitting=False,target_truth_reads=0,
          train_peak_cuda_bytes=retired_peak,test_peak_cuda_bytes=torch.cuda.max_memory_allocated()))
    print('EXACT_SPEED_BENCHMARKED',dataset,flush=True)


def dispatch(runtime):
    rt=read(runtime)
    if rt['run_id'] not in (RUN,CHANNEL_RUN):
        raise ValueError('Unexpected immutable first-increment speed run')
    root=Path(rt['run_root'])
    root.mkdir(exist_ok=False)
    try:
        free=dict(x.replace(' ','').split(',') for x in subprocess.check_output(
            ['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],text=True).splitlines())
        devices={'lora':GPU['lora']} if rt['run_id']==CHANNEL_RUN else GPU
        if any(int(free[str(gpu)])<8192 for gpu in devices.values()):
            raise RuntimeError('Insufficient free GPU memory for the registered benchmark')
        workers={}
        for dataset,gpu in devices.items():
            env=dict(os.environ,CUDA_VISIBLE_DEVICES=str(gpu),OMP_NUM_THREADS='2',OPENBLAS_NUM_THREADS='1')
            with (root/(dataset+'.log')).open('x',encoding='utf8') as log:
                workers[dataset]=subprocess.Popen([sys.executable,'-u','-m',__spec__.name,'bench',str(runtime),dataset],
                    env=env,stdin=subprocess.DEVNULL,stdout=log,stderr=subprocess.STDOUT)
        write(root/'state.json',dict(status='BENCH',pids={d:p.pid for d,p in workers.items()},gpus=devices))
        codes={d:p.wait() for d,p in workers.items()}
        if any(codes.values()):
            raise RuntimeError(f'Exact throughput benchmark failed: {codes}')
        write(root/'state.json',dict(status='BENCHMARKED'),exclusive=False)
    except Exception as error:
        write(root/'state.json',dict(status='FAILED',error=str(error)),exclusive=False)
        raise


def publish(repo,output,context,ssh_config,lora_channel=False):
    from experiments.pamf_lora_main.dura_real_gain_paired_wisig import source_paths
    from experiments.pamf_lora_main.publish import release, release_commit
    from experiments.pamf_lora_main.w24_wide_transfer import TRAIN_RUN

    context=read(context)
    rt={k:context[k] for k in ('project','python','frozen_sources')}
    project=PurePosixPath(rt['project'])
    runs,releases=project/'runs',project/'releases'
    full=releases/'20261122-phase1-lora-full-aligned-data-r01-release'
    external=[full,runs/LORA_ACTION,runs/LORA_GAIN,releases/f'{LORA_GAIN}-release',
              releases/f'{TRAIN_RUN}-release',runs/frozen.CARRY_RUNS['lora']]
    if not lora_channel:
        external.extend((*source_paths(project)[1:],runs/screen.REFERENCE,runs/frozen.CARRY_RUNS['wisig']))
    name=CHANNEL_RUN if lora_channel else RUN
    rt.update(run_id=name,runner=__spec__.name,code_commit=release_commit(repo),
              release_root=str(releases/f'{name}-release'),run_root=str(runs/name),
              native_target_root=str(full/'data/target'),external_releases=list(map(str,external)))
    release(repo,output,rt,ssh_config,archive_extras=('tools/r17_activation_factorization.py',))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    sub=parser.add_subparsers(dest='action',required=True)
    sub.add_parser('dispatch').add_argument('runtime',type=Path)
    bench=sub.add_parser('bench')
    bench.add_argument('runtime',type=Path)
    bench.add_argument('dataset',choices=tuple(GPU))
    pub=sub.add_parser('publish')
    for name in ('repo','output','context','ssh-config'):
        pub.add_argument('--'+name,type=Path,required=True)
    pub.add_argument('--lora-channel',action='store_true')
    args=parser.parse_args()
    if args.action=='publish':
        publish(args.repo,args.output,args.context,args.ssh_config,lora_channel=args.lora_channel)
    elif args.action=='dispatch':
        dispatch(args.runtime)
    else:
        benchmark(read(args.runtime),args.dataset)

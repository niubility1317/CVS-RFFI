"""Additional frozen-model practical-channel realizations on fixed packet IDs."""
import argparse
import csv
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from . import full_cohort as base

RUN='20261204-phase1-dura-channel-repeats-m2-r01'
SEEDS=(2026120402,2026120403)
WORKER_MODULE='experiments.pamf_advisor_supplements.channel_realizations'
TASKS=base.TASKS
COUNT=3072
PANEL_SEED=20261124
PANELS=('clean',*(f'fresh_{v}' for v in base.VIEWS[1:]))
ROUTES=('raw','dura')


def locked_indices(length,task):
    if task not in TASKS or length<COUNT:raise ValueError('invalid fixed sample population')
    return np.sort(np.random.default_rng(PANEL_SEED+TASKS.index(task)).choice(length,COUNT,replace=False))


def population(root,classes,task):
    from experiments.cric_dura_comparison.evaluation import handle
    manifest,ids,positions=handle(root,classes)
    selected=locked_indices(len(ids),task)
    return manifest,ids[selected],selected if positions is None else positions[selected]


def validate_score(c):
    if set(c)&{'source_output','source_contract','source_smoke','frozen_sources','g'}:
        raise ValueError('truth scorer cannot receive model or source input')


def models(c):
    base.reject_truth(c)
    from experiments.pamf_paper_completion.runner import activate
    activate(c)
    from experiments.cric_dura_comparison.frozen_inference import load_G
    from experiments.pamf_paper_completion.model import load_reader
    contract=base._read(c['source_contract'])
    reader,_=load_reader(c['source_output'],contract,c['paper_row'],'cuda:0')
    g=load_G(c['g'],contract,'cuda:0')
    return reader,g,contract


def smoke(c):
    import torch
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_stage2_inference.engine import InferenceEngine
    reader,g,_=models(c)
    x=tensor(np.asarray(np.load(c['source_smoke'],mmap_mode='r',allow_pickle=False)[:4],dtype=np.float32),'cuda:0')
    with torch.inference_mode():
        y=InferenceEngine(g,reuse=True,graph=True,native=False)(x)[0]
        base.logits(reader,x);base.logits(reader,y)
    base._write(c['smoke_output'],dict(status='PASS',source_count=len(x),target_reads=0))
    print('CHANNEL_REALIZATION_NO_QUERY_SMOKE_PASS',flush=True)


def predict(c):
    import torch
    if c['channel_seed'] not in SEEDS:raise ValueError('unregistered channel seed')
    reader,g,contract=models(c)
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_stage2_inference.engine import InferenceEngine
    from experiments.pamf_channel_pl.restored_source import snapshot,unchanged
    from . import dura
    dura.SEED=c['channel_seed']
    call=InferenceEngine(g,reuse=True,graph=True,native=False)
    before=[snapshot(m) for m in (reader,g)]
    out=Path(c['output_root']);out.mkdir(parents=True,exist_ok=False)
    for task in TASKS:
        manifest,ids,pos=population(c['views'][task],contract['classes'],task)
        with np.load(Path(c['original_sample'])/(task+'.npz'),allow_pickle=False) as previous:
            if not np.array_equal(previous['ids'],ids):raise ValueError('locked physical samples differ from earlier channel panel')
        clean=np.asarray(np.load(manifest['clean_ref'],mmap_mode='r',allow_pickle=False)[pos],dtype=np.float32)
        values={}
        for panel in PANELS:
            received=clean if panel=='clean' else dura.simulated(clean,ids,panel)
            raw=[];restored=[]
            with torch.inference_mode():
                for start in range(0,len(ids),128):
                    x=tensor(np.ascontiguousarray(received[start:start+128]),'cuda:0')
                    y=call(x)[0]
                    raw.extend(base.logits(reader,x).argmax(1).cpu().tolist())
                    restored.extend(base.logits(reader,y).argmax(1).cpu().tolist())
            values['raw__'+panel]=np.asarray(raw,dtype=np.int64)
            values['dura__'+panel]=np.asarray(restored,dtype=np.int64)
            print('CHANNEL_REPEAT_PREDICTED',c['channel_seed'],task,panel,len(ids),flush=True)
        np.savez(out/(task+'.npz'),ids=ids,**values)
    if any(not unchanged(m,s) for m,s in zip((reader,g),before)):
        raise ValueError('frozen model changed')
    base._write(out/'complete.json',dict(status='ALL_PREDICTIONS_COMPLETE',truth_read=False,query_fit=False,
        count_per_task=COUNT,panels=list(PANELS),routes=list(ROUTES)))


def score(c):
    validate_score(c)
    from . import dura
    dura.COUNT=COUNT;dura.PANELS=PANELS;dura.METHODS=ROUTES;dura.population=population
    dura.score(c)


def prepare(rt,root):
    context=base._read(rt['context']);h=context['handles']['F0'];project=Path(rt['project'])
    sources=base._read(project/'runs'/base.PAPER/'sources.json');old=sources[base.original_row(base.SEEDS[0])]
    g=context['caches']['F0']['LU']['G']
    if g['kind']!='original_F0_LU' or g['roles']!='LU':raise ValueError('unexpected original G')
    common=dict(source_contract=h['source_contract'],source_output=old['source_output'],paper_row=old['row'],
        source_smoke=str(Path(h['source_cache'])/'L_s_x.npy'),frozen_sources=context['runtime']['frozen_sources'],g=g,
        views={k:h['tests'][k]['views_root'] for k in TASKS},
        original_sample=str(project/'runs/20261124-phase1-pamf-dura-advisor-s2026092701-r01/predictions'),
        smoke_output=str(root/'smoke.json'))
    base.reject_truth(common);base._write(root/'smoke-config.json',common)
    for seed in SEEDS:
        row=root/str(seed)
        pred=dict(common,channel_seed=seed,output_root=str(row/'predictions'))
        scorer=dict(prediction_output=pred['output_root'],classes=h['classes'],tests={k:h['tests'][k] for k in TASKS},
                    output_root=str(row/'scores'))
        base.reject_truth(pred);validate_score(scorer)
        base._write(root/f'predict-{seed}.json',pred);base._write(root/f'score-{seed}.json',scorer)


def summarize(root):
    result=[]
    for seed in SEEDS:
        with (root/str(seed)/'scores'/'scores.csv').open(encoding='utf-8',newline='') as f:rows=list(csv.DictReader(f))
        for task in TASKS:
            for route in ROUTES:
                selected=[float(r['accuracy'])*100 for r in rows if r['task']==task and r['route']==route
                          and r['dimension']=='overall' and r['panel']!='clean']
                if len(selected)!=6:raise ValueError('incomplete fresh-channel scoring')
                result.append(dict(channel_seed=seed,task=task,route=route,six_accuracy_pct=statistics.mean(selected)))
    with (root/'summary.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(result[0]));writer.writeheader();writer.writerows(result)
    base._write(root/'summary.json',dict(status='ANALYZED',rows=result,sample_per_task=COUNT,model_seed=base.SEEDS[0]))


def dispatch(rt):
    root=Path(rt['run_root']);root.mkdir(parents=True,exist_ok=False);(root/'logs').mkdir()
    state=dict(status='PREPARING',pid=os.getpid(),code_commit=rt['code_commit'],jobs={});base._write(root/'pipeline_state.json',state)
    prepare(rt,root);active={}
    def available():
        from experiments.pamf_repl_completion.runner import processes as pending_workers
        output=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free','--format=csv,noheader,nounits'],text=True)
        gpus=[(int(a),b.strip(),int(c)) for a,b,c in (line.split(',') for line in output.splitlines())]
        output=subprocess.check_output(['nvidia-smi','--query-compute-apps=gpu_uuid,pid','--format=csv,noheader,nounits'],text=True)
        processes=[(a.strip(),int(b)) for a,b in (line.split(',') for line in output.splitlines())]
        uuids={index:uuid for index,uuid,_ in gpus}
        processes.extend((uuids[gpu],pid) for pid,gpu in pending_workers().items() if gpu in uuids)
        own={v['gpu']:v['pid'] for _,v in active.values() if v['gpu'] is not None}
        return base.eligible_gpus(gpus,processes,own,rt['allowed_gpus'],rt['min_free_mib'])
    def launch(action,seed,gpu):
        key='smoke' if action=='smoke' else f'{action}-{seed}'
        config=root/('smoke-config.json' if action=='smoke' else f'{action}-{seed}.json')
        cmd=[rt['python'],'-u','-m',WORKER_MODULE,action,'--config',str(config)]
        env=dict(os.environ,PYTHONPATH=rt['release_root'],CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        log=root/'logs'/(key+'.log')
        with log.open('x') as f:p=subprocess.Popen(cmd,cwd=rt['release_root'],env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        info=dict(status='RUNNING',pid=p.pid,gpu=gpu,cwd=rt['release_root'],argv=cmd,log=str(log))
        state['jobs'][key]=info;base._write(root/'pipeline_state.json',state)
        return p,info
    state['status']='WAITING_FOR_SMOKE_GPU';base._write(root/'pipeline_state.json',state)
    while True:
        ready = available()
        if ready: break
        time.sleep(15)
    p,item=launch('smoke',None,ready[0]);rc=p.wait()
    ok=rc==0 and (root/'smoke.json').is_file() and base._read(root/'smoke.json')['status']=='PASS'
    item.update(status='COMPLETE' if ok else 'FAILED',exit_code=rc)
    if not ok:state['status']='FAILED_NO_QUERY_SMOKE';base._write(root/'pipeline_state.json',state);return
    queued=list(SEEDS);score_queue=[];failed=False;state['status']='RUNNING'
    while queued or score_queue or active:
        for key,(p,item) in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            action,seed_text=key.split('-');seed=int(seed_text)
            artifact=root/seed_text/('predictions' if action=='predict' else 'scores')/'complete.json'
            expected='ALL_PREDICTIONS_COMPLETE' if action=='predict' else 'SCORED_COMPLETE'
            ok=rc==0 and artifact.is_file() and base._read(artifact).get('status')==expected
            item.update(status='COMPLETE' if ok else 'FAILED',exit_code=rc);del active[key]
            if not ok:failed=True
            elif action=='predict':score_queue.append(seed)
        if not failed:
            for gpu in available():
                if not queued:break
                seed=queued.pop(0);active[f'predict-{seed}']=launch('predict',seed,gpu)
            if score_queue and not any(k.startswith('score-') for k in active):
                seed=score_queue.pop(0);active[f'score-{seed}']=launch('score',seed,None)
        state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else 'RUNNING',queued_predict=queued,
                     queued_score=score_queue,updated_at=time.time());base._write(root/'pipeline_state.json',state)
        if failed and not active:return
        if queued or score_queue or active:time.sleep(15)
    summarize(root);state['status']='ANALYZED';base._write(root/'pipeline_state.json',state)


if __name__ == '__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['dispatch','smoke','predict','score']);p.add_argument('--config',required=True)
    args=p.parse_args();globals()[args.action](base._read(args.config))

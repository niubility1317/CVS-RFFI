"""Two independent full F0 DURA lineages, followed by fixed 3-F evaluation."""
import argparse
import csv
import json
import os
from pathlib import Path
import statistics
import subprocess
import time

import numpy as np

from . import full_cohort as base

RUN = '20261204-phase1-dura-f0-replicas-m2-r01'
G_SEEDS = (2026092702, 2026092703)
WORKER_MODULE = 'experiments.pamf_advisor_supplements.f0_dura_replicas'
F_SEEDS = base.SEEDS
TASKS, VIEWS = base.TASKS, base.VIEWS
READOUTS = ('raw', 'DURA-original', 'DURA-retrained')


def training_config(cache, seed, root, commit):
    if seed not in G_SEEDS or cache.get('roles') != 'LU':
        raise ValueError('Only registered F0 LU scratch restorer replicas are allowed')
    return dict(run_id=RUN, row_id=f'G-LU-s{seed}', model_seed=seed, stage='G',
        output_root=str(Path(root)/'G'/str(seed)/'source'), cache=cache, code_commit=commit)


def make_jobs(root):
    root = Path(root)
    jobs = []
    for g in G_SEEDS:
        jobs.append(dict(id=f'train-{g}', action='train', g=g, depends=[],
            artifact=str(root/'G'/str(g)/'source'/'complete.json'), expected='SOURCE_FROZEN'))
        jobs.append(dict(id=f'cache-{g}', action='cache', g=g, depends=[f'train-{g}'],
            artifact=str(root/'G'/str(g)/'restored'/'complete.json'), expected='DURA_IQ_CACHE_COMPLETE'))
        for f in F_SEEDS:
            cell=root/'readouts'/f'g{g}-f{f}'
            jobs.append(dict(id=f'predict-{g}-{f}', action='predict', g=g, f=f, depends=[f'cache-{g}'],
                artifact=str(cell/'predictions'/'complete.json'), expected='ALL_PREDICTIONS_COMPLETE'))
            jobs.append(dict(id=f'score-{g}-{f}', action='score', g=g, f=f, depends=[f'predict-{g}-{f}'],
                artifact=str(cell/'scores'/'complete.json'), expected='SCORED_COMPLETE'))
    return jobs


def prepare(rt, root):
    context=base._read(rt['context']); h=context['handles']['F0']; project=Path(rt['project'])
    sources=base._read(project/'runs'/base.PAPER/'sources.json')
    lineage=project/'runs/20261021-phase1-T1-DURA-G-lineage-m35-r01/g_data'
    cache=base._read(lineage/'selectors.json')['F0-LU']
    if (cache['roles']!='LU' or cache['reused_observations']!=63000 or cache['new_observations']!=0
            or base._read(cache['source_contract'])!=base._read(h['source_contract'])):
        raise ValueError('F0 source roles or cached observation contract differ')
    frozen=context['runtime']['frozen_sources']
    oldg=context['caches']['F0']['LU']['G']
    if oldg['kind']!='original_F0_LU' or oldg['roles']!='LU':
        raise ValueError('original F0 restorer differs')
    smoke_old=sources[base.original_row(F_SEEDS[0])]
    smoke=dict(source_contract=h['source_contract'],source_output=smoke_old['source_output'],
        paper_row=smoke_old['row'],source_smoke=str(Path(h['source_cache'])/'L_s_x.npy'),
        frozen_sources=frozen,g=oldg,single={'kind':'G_ablation','arm':'coarse_only','checkpoint':str(
            project/'runs/20261021-phase1-T1-DURA-G-ablation-m21-r01/coarse_only-s2026092701/source/final.pt')},
        smoke_output=str(root/'smoke.json'))
    base.reject_truth(smoke); base._write(root/'smoke.json.config',smoke)
    for gseed in G_SEEDS:
        train=training_config(cache,gseed,root,rt['code_commit']);train['frozen_sources']=frozen
        base._write(root/f'train-{gseed}.json',train)
        trained=Path(train['output_root'])
        spec=dict(kind='contract_matched',roles='LU',source_contract=h['source_contract'],checkpoint=str(trained/'r69'/'final.pt'))
        cache_config=dict(run_id=RUN,row_id=f'g{gseed}',protocol_id='F0',readout='DURA-LU',G=spec,
            source_contract=h['source_contract'],source_cache=h['source_cache'],frozen_sources=frozen,
            source_output=str(trained),tests={k:{'views_root':h['tests'][k]['views_root']} for k in TASKS},
            output_root=str(root/'G'/str(gseed)/'restored'))
        base.reject_truth(cache_config);base._write(root/f'cache-{gseed}.json',cache_config)
        for fseed in F_SEEDS:
            old=sources[base.original_row(fseed)];row=old['row']
            if row['model_seed']!=fseed or row['method']!='ssl' or not row['permuted']:
                raise ValueError('Unexpected paper F source identity')
            cell=root/'readouts'/f'g{gseed}-f{fseed}';row_id=f'g{gseed}-f{fseed}'
            pred=dict(run_id=RUN,row_id=row_id,model_seed=fseed,G_seed=gseed,paper_row=row,
                source_contract=h['source_contract'],source_output=old['source_output'],frozen_sources=frozen,
                previous_predictions=str(project/'runs'/base.PAPER/'readouts'/base.original_row(fseed)/'predictions'),
                restored_cache=cache_config['output_root'],tests=cache_config['tests'],output_root=str(cell/'predictions'))
            base.reject_truth(pred);base._write(root/f'predict-{gseed}-{fseed}.json',pred)
            score=dict(run_id=RUN,row_id=row_id,model_seed=fseed,protocol_id='F0',classes=h['classes'],
                source_days=[1,2,3],tests={k:h['tests'][k] for k in TASKS},views=list(VIEWS),readouts=list(READOUTS),
                prediction_output=pred['output_root'],output_root=str(cell/'scores'))
            base._write(root/f'score-{gseed}-{fseed}.json',score)
    return make_jobs(root)


def train(c):
    base.reject_truth(c)
    if c['model_seed'] not in G_SEEDS or c['stage']!='G' or c['cache']['roles']!='LU':
        raise ValueError('invalid replica source config')
    from experiments.cric_dura_comparison.pipeline import worker
    worker(c)


def cache(c):
    base.reject_truth(c)
    trained=base._read(Path(c['source_output'])/'complete.json')
    from experiments.cric_dura_comparison.g_lineage import STAGES
    if (trained['status']!='SOURCE_FROZEN' or trained['stages']!=list(STAGES) or trained['updates']!=39520
            or trained['checkpoint']!=c['G']['checkpoint'] or any(trained[k]!=0 for k in ('TX_labels_read','F_reads','target_reads'))):
        raise ValueError('complete source-only independent G required')
    from experiments.pamf_paper_completion.runner import activate
    activate(c)
    from experiments.cric_dura_comparison import external_dura
    external_dura.tasks=lambda _:list(TASKS)
    external_dura.CACHE=RUN
    external_dura.cache(c)


def predict(c):
    import torch
    base.reject_truth(c)
    from experiments.pamf_paper_completion.runner import activate
    activate(c)
    from experiments.cric_dura_comparison.evaluation import handle
    from experiments.cric_dura_comparison.io import tensor
    from experiments.pamf_paper_completion.model import load_reader
    from experiments.pamf_channel_pl.restored_source import snapshot,unchanged
    contract=base._read(c['source_contract']);reader,_=load_reader(c['source_output'],contract,c['paper_row'],'cuda:0')
    before=snapshot(reader); cache_root=Path(c['restored_cache']);d=base._read(cache_root/'complete.json')
    if (d['status']!='DURA_IQ_CACHE_COMPLETE' or d['run_id']!=RUN or d['row_id']!=f'g{c["G_seed"]}'
            or d['protocol_id']!='F0' or d['readout']!='DURA-LU' or d['truth_read'] or d['F_reads']!=0):
        raise ValueError('new G cache completion or identity differs')
    out=Path(c['output_root']);out.mkdir(parents=True,exist_ok=False)
    previous=Path(c['previous_predictions']);meta=base._read(previous/'complete.json');counts={}
    for task in TASKS:
        _,ids,_=handle(c['tests'][task]['views_root'],contract['classes'])
        if len(ids)!=base.COUNTS[task]:raise ValueError('fixed target population differs')
        with np.load(cache_root/task/'index.npz',allow_pickle=False) as i:
            if not np.array_equal(i['ids'],ids):raise ValueError('restored cache physical IDs differ')
        with np.load(previous/task/'predictions.npz',allow_pickle=False) as old:
            prior=base.validate_previous(meta,old,ids,c['model_seed'])
        values={}
        for view in VIEWS:
            values['raw__'+view]=prior['raw__'+view]
            values['DURA-original__'+view]=prior['DURA-LU__'+view]
            data=np.load(cache_root/task/(view+'.npy'),mmap_mode='r',allow_pickle=False)
            if data.dtype!=np.float32 or data.shape!=(len(ids),2,256):raise ValueError('invalid restored cache')
            decisions=[]
            with torch.inference_mode():
                for start in range(0,len(ids),128):
                    x=tensor(np.ascontiguousarray(data[start:start+128]),'cuda:0')
                    decisions.extend(base.logits(reader,x).argmax(1).cpu().tolist())
            values['DURA-retrained__'+view]=np.asarray(decisions,dtype=np.int64)
            print('REPLICA_PREDICTED',c['G_seed'],c['model_seed'],task,view,len(ids),flush=True)
        folder=out/task;folder.mkdir();np.savez(folder/'predictions.npz',ids=ids,**values)
        counts[task]=dict(count=len(ids),views=list(VIEWS),readouts=list(READOUTS))
    if not unchanged(reader,before):raise ValueError('frozen classifier changed')
    base._write(out/'complete.json',dict(status='ALL_PREDICTIONS_COMPLETE',run_id=RUN,row_id=c['row_id'],
        tests=counts,views=list(VIEWS),readouts=list(READOUTS),truth_read=False,query_fit=False))


def score(c):
    base.score(c)


def summarize(root):
    summary=[]
    for g in G_SEEDS:
        data=[]
        for f in F_SEEDS:
            result=base._read(root/'readouts'/f'g{g}-f{f}'/'scores'/'scores.json')
            if not result['truth_last'] or not result['target_feedback_forbidden']:raise ValueError('truth-last score missing')
            data.extend(dict(f_seed=f,**r) for r in result['results'] if r['dimension']=='overall')
        for task in TASKS:
            for route in READOUTS:
                for view in (*VIEWS,'six_practical_mean'):
                    values=[]
                    for f in F_SEEDS:
                        items=[r['accuracy']*100 for r in data if r['f_seed']==f and r['test']==task and r['readout']==route
                               and (r['view']==view if view!='six_practical_mean' else r['view'] in VIEWS[1:])]
                        if len(items)!=(1 if view!='six_practical_mean' else 6):raise ValueError('incomplete score cell')
                        values.append(statistics.mean(items))
                    summary.append(dict(G_seed=g,test=task,readout=route,view=view,F_count=3,
                        mean_pct=statistics.mean(values),F_sd_pp=statistics.stdev(values)))
    with (root/'summary.csv').open('x',encoding='utf-8',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(summary[0]));writer.writeheader();writer.writerows(summary)
    base._write(root/'summary.json',dict(status='ANALYZED',G_seeds=list(G_SEEDS),F_seeds=list(F_SEEDS),rows=summary))


def dispatch(rt):
    root=Path(rt['run_root']);root.mkdir(parents=True,exist_ok=False);(root/'logs').mkdir()
    state=dict(status='PREPARING',pid=os.getpid(),code_commit=rt['code_commit'],jobs={})
    base._write(root/'pipeline_state.json',state)
    jobs=prepare(rt,root);by={j['id']:j for j in jobs};active={};failed=False
    state['jobs']={j['id']:dict(status='QUEUED') for j in jobs}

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

    def launch(action,key,gpu,config):
        cmd=[rt['python'],'-u','-m',WORKER_MODULE,action,'--config',str(config)]
        env=dict(os.environ,PYTHONPATH=rt['release_root'],CUDA_VISIBLE_DEVICES='' if gpu is None else str(gpu),
                 OMP_NUM_THREADS='2',MKL_NUM_THREADS='2',OPENBLAS_NUM_THREADS='2')
        log=root/'logs'/f'{key}.log'
        with log.open('x') as f:
            child=subprocess.Popen(cmd,cwd=rt['release_root'],env=env,stdin=subprocess.DEVNULL,stdout=f,stderr=subprocess.STDOUT,start_new_session=True)
        info=dict(status='RUNNING',pid=child.pid,gpu=gpu,cwd=rt['release_root'],argv=cmd,log=str(log))
        state['jobs'][key]=info;base._write(root/'pipeline_state.json',state)
        return child,info

    state['status']='WAITING_FOR_SMOKE_GPU';base._write(root/'pipeline_state.json',state)
    while True:
        ready = available()
        if ready: break
        time.sleep(15)
    p,item=launch('smoke','smoke',ready[0],root/'smoke.json.config')
    rc=p.wait();ok=rc==0 and (root/'smoke.json').is_file() and base._read(root/'smoke.json')['status']=='PASS'
    item.update(status='COMPLETE' if ok else 'FAILED',exit_code=rc)
    if not ok:
        state['status']='FAILED_NO_QUERY_SMOKE';base._write(root/'pipeline_state.json',state);return
    state['status']='RUNNING';base._write(root/'pipeline_state.json',state)
    while True:
        for key,(p,item) in list(active.items()):
            rc=p.poll()
            if rc is None:continue
            j=by[key];path=Path(j['artifact'])
            ok=rc==0 and path.is_file() and base._read(path).get('status')==j['expected']
            item.update(status='COMPLETE' if ok else 'FAILED',exit_code=rc);del active[key]
            if not ok:failed=True
        queued=[j for j in jobs if state['jobs'][j['id']]['status']=='QUEUED']
        ready=[j for j in queued if all(state['jobs'][d]['status']=='COMPLETE' for d in j['depends'])] if not failed else []
        scores=[j for j in ready if j['action']=='score']
        if scores and not any(k.startswith('score-') for k in active):
            j=scores[0];active[j['id']]=launch(j['action'],j['id'],None,root/(j['id']+'.json'));ready.remove(j)
        for gpu in available():
            candidates=[j for j in ready if j['action']!='score']
            if not candidates:break
            j=candidates[0];active[j['id']]=launch(j['action'],j['id'],gpu,root/(j['id']+'.json'));ready.remove(j)
        state.update(status='PARTIAL_TECHNICAL_FAILURE' if failed else 'RUNNING',updated_at=time.time())
        base._write(root/'pipeline_state.json',state)
        if failed and not active:return
        if not queued and not active:break
        time.sleep(15)
    summarize(root);state['status']='ANALYZED';base._write(root/'pipeline_state.json',state)


if __name__ == '__main__':
    parser=argparse.ArgumentParser();parser.add_argument('action',choices=['dispatch','smoke','train','cache','predict','score'])
    parser.add_argument('--config',required=True);args=parser.parse_args()
    (base.smoke if args.action=='smoke' else globals()[args.action])(base._read(args.config))

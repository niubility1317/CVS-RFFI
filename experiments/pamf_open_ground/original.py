"""Read-only audit of the eight actual six-class E50 students. No trainable branches."""
import os
from pathlib import Path
import sys
from time import perf_counter
import numpy as np
import torch

from .metrics import threshold
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array, extract

REUSE='20261229-phase1-pamf-transfer-wisig-m16-r03/tangent_full'
ROWS=['original_'+str(SEED+i) for i in range(8)]


def check_reuse(state,predicted,tau):
    require(state['seed']==SEED and state['base']==SOURCE_RUN and
            state['trained']==list(range(6)) and not state['held'] and
            state['frozen_backbone_classes']==6 and state['base_updates']==0 and
            state['target_reads']==0 and abs(state['thresholds']['native']-tau)<1.e-5 and
            state['row']==predicted['row']=='tangent_full' and
            predicted['validation_updates']==predicted['default_logit_max_change']==0 and
            predicted['views']==[[s,27000 if s=='clean' else 1800] for s in SCENES],
            'Wrong original checkpoint, reference threshold or validation scope')


@torch.no_grad()
def run(row):
    require(row in ROWS,'Unregistered E50 model')
    seed=int(row.split('_')[1])
    project=Path.cwd().parents[1]
    out=project/'runs'/Path.cwd().name.removesuffix('-release')/row
    out.mkdir()
    start=perf_counter()
    torch.set_num_threads(1)
    rt,c,files=ground_context(project)
    rt['PAMF_sources']={str(seed):str(project/'runs'/SOURCE_RUN/'F'/
        f'main_split-repl-shuffled_time-3view-s{seed}'/'source')}
    reader=frozen(rt,c,'cuda:0',seed=seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    x,order,_,_=source_rows(files,c,'L_s')
    _,z,logits=extract(reader,x[order.ravel()],True)
    require(z.shape==(6300,160) and logits.shape==(6300,6) and
            not any(p.requires_grad for p in reader.parameters()),'Original E50 smoke')
    tau=threshold(array(z).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,flush=True)
    reuse=seed==SEED
    if reuse:
        prior=project/'runs'/REUSE
        saved=read(prior/'freeze.json')
        done=read(prior/'predicted.json')
        check_reuse(saved,done,tau)
        tau=saved['thresholds']['native']
    write(out/'freeze.json',dict(row=row,seed=seed,source=SOURCE_RUN,epochs=50,updates=11100,
          base_updates=0,params=232993,held=[],trained=list(range(6)),thresholds=dict(native=tau),
          source_only=True,U_reads=0,target_reads=0,prediction_source=REUSE if reuse else None))
    print('FROZEN',row,flush=True)
    if reuse:
        views=done['views']
        print('REUSED_SOURCE_PRED',row,7,flush=True)
    else:
        v,order,rx,day=source_rows(files,c,'V')
        views=[]
        for scene in SCENES:
            ids=order[:,:,:300 if scene=='clean' else 20].ravel()
            iq=v[ids] if scene=='clean' else simulate(v,ids,rx,day,c['role_ids']['V'],scene)
            _,z,logits=extract(reader,iq,True)
            with (out/(scene+'.npz')).open('xb') as f:
                np.savez(f,ids=np.asarray(c['role_ids']['V'])[ids],native=array(z),pred=array(logits.argmax(1)))
            views.append([scene,len(ids)])
            print('SOURCE_PRED',row,scene,len(ids),round(perf_counter()-start,2),flush=True)
    write(out/'predicted.json',dict(row=row,views=views,validation_updates=0,default_logit_max_change=0.,
          seconds=perf_counter()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(sys.argv[1])

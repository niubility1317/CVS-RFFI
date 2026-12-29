"""Read-only PGT2 front end on Phase1 V. No target access or model selection."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .metrics import threshold
from .original import REUSE
from .source import SEED, SOURCE_RUN, frozen, ground_context, read, require, simulate, source_rows, write
from .worker import SCENES, array, tensor

ROWS=['pgt2_'+str(SEED+i) for i in range(3)]
BASE='20261229-phase1-pamf-original-e50-wisig-m8-r28'
DEPLOY='20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01'
RECIPE=['PGD0',1.04,1.,2.25,.25]


def validate(cfg):
    require(cfg['rows']==ROWS and cfg['steps']==cfg['epochs']==0 and cfg['source_run']==SOURCE_RUN
            and cfg['base']==BASE and cfg['deployment']==DEPLOY and cfg['diagnostic_only'] is True
            and cfg['role']=='V' and cfg['window']=='phase1_original','Expect paired E50 source diagnostic')


def check_export(meta):
    expected=dict(side='wisig',key='PGT2',center='C0',parent_key='LCF1',recipe=RECIPE,
                  packets=4800,source_observations=62400,steps=4800,parameters=559019,
                  U_label_reads=0,target_reads=0,f_updated=False)
    require(all(meta.get(k)==v for k,v in expected.items()),'Wrong PGT2 deployment state')


def load_front(project):
    folder=project/'runs'/DEPLOY/'wisig'/'PGT2'
    check_export(read(folder/'frozen.json'))
    sys.path.insert(0,str(project/'releases'/(DEPLOY+'-release')))
    from pagr_edit_balance import EditBalance
    net=EditBalance('PGT2',256)
    net.load_state_dict(torch.load(folder/'final.pt',map_location='cpu',weights_only=True),strict=True)
    require(list(net.recipe)==RECIPE and sum(p.numel() for p in net.parameters())==559019,
            'Wrong recovery architecture or gains')
    return net.cuda().eval().requires_grad_(False)


def recover(net,x):
    require(x.ndim==3 and x.shape[1:]==(2,256) and x.dtype==torch.float32,'Expected WiSig I/Q')
    y=net(torch.complex(x[:,0],x[:,1]))
    require(y.dtype==torch.complex64 and y.shape==x[:,0].shape and bool(torch.isfinite(y).all()),
            'Invalid recovered packet')
    return torch.view_as_real(y).transpose(1,2).contiguous()


@torch.no_grad()
def extract(net,reader,samples):
    features=[]
    labels=[]
    for i in range(0,len(samples),128):
        iq=recover(net,tensor(samples[i:i+128]))
        z=reader.features(iq)
        logits=reader.classify_features(z)
        require(z.shape==(len(iq),160) and logits.shape==(len(iq),6)
                and bool(torch.isfinite(z).all() and torch.isfinite(logits).all()),'Invalid PAMF')
        features.append(z)
        labels.append(logits.argmax(1))
    return array(torch.cat(features)),array(torch.cat(labels))


@torch.no_grad()
def run(row):
    require(row in ROWS,'Unexpected E50 seed')
    start=perf_counter()
    seed=int(row.split('_')[1])
    project=Path.cwd().parents[1]
    out=project/'runs'/Path.cwd().name.removesuffix('-release')/row
    out.mkdir()
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    prior=project/'runs'/BASE/('original_'+str(seed))
    parent=read(prior/'freeze.json')
    require(parent['seed']==seed and parent['source']==SOURCE_RUN and parent['epochs']==50
            and parent['base_updates']==parent['target_reads']==0 and not parent['held']
            and parent['prediction_source']==(REUSE if seed==SEED else None),'Invalid raw E50 pair')
    rt,c,files=ground_context(project)
    rt['PAMF_sources']={str(seed):str(project/'runs'/SOURCE_RUN/'F'/
        f'main_split-repl-shuffled_time-3view-s{seed}'/'source')}
    reader=frozen(rt,c,'cuda:0',seed=seed)
    net=load_front(project)
    x,order,_,_=source_rows(files,c,'L_s')
    z,_=extract(net,reader,x[order.ravel()])
    tau=threshold(z.reshape(15,6,70,160))
    fixed=parent['thresholds']['native']
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,fixed,flush=True)
    raw=project/'runs'/REUSE if seed==SEED else prior
    write(out/'freeze.json',dict(row=row,seed=seed,source=SOURCE_RUN,epochs=50,updates=11100,
          base_updates=0,params=232993,held=[],trained=list(range(6)),thresholds=dict(native=tau),
          initial_tau=fixed,source_only=True,U_reads=0,target_reads=0,front=DEPLOY,raw=str(raw),
          recovery_parameters=559019,diagnostic_only=True,selection_allowed=False))
    print('FROZEN',row,flush=True)
    v,order,rx,day=source_rows(files,c,'V')
    views=[]
    for scene in SCENES:
        ids=order[:,:,:300 if scene=='clean' else 20].ravel()
        physical=np.asarray(c['role_ids']['V'])[ids]
        with np.load(raw/(scene+'.npz'),allow_pickle=False) as pr:
            require(np.array_equal(pr['ids'],physical),'Unpaired raw IDs')
        iq=v[ids] if scene=='clean' else simulate(v,ids,rx,day,c['role_ids']['V'],scene)
        z,pred=extract(net,reader,iq)
        with (out/(scene+'.npz')).open('xb') as f:
            np.savez(f,ids=physical,native=z,pred=pred)
        views.append([scene,len(ids)])
        print('SOURCE_PRED',row,scene,len(ids),round(perf_counter()-start,2),flush=True)
    write(out/'predicted.json',dict(row=row,views=views,validation_updates=0,
          seconds=perf_counter()-start,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
          peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(sys.argv[1])

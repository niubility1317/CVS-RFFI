"""Paired, no-update validation on new simulated radio populations."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import reference_open, synthetic
from .metrics import threshold
from .reinforce import native_features
from .source import (SEED, SOURCE_RUN, frozen, ground_context, read, require,
                     source_rows, write)
from .worker import array

ROWS={f'population_{sd}':sd for sd in range(SEED,SEED+3)}
POPULATIONS=list(range(2026123101,2026123125))
METHODS=['E50','repl','p60a','p60b','p60c']
RUNS={44:'20261229-phase1-pamf-e75-long-open-wisig-m8-r44',
      46:'20261230-phase1-pamf-e75-real-protection-wisig-m8-r46',
      47:'20261230-phase1-pamf-e75-paired-seeds-wisig-m8-r47'}


def validate(cfg):
    require(cfg['rows']==list(ROWS) and cfg['seeds']==ROWS and cfg['source_run']==SOURCE_RUN
            and cfg['continuations']=={str(n):v for n,v in RUNS.items()}
            and cfg['populations']==POPULATIONS and cfg['methods']==METHODS
            and (cfg['epochs'],cfg['steps'],cfg['stop_epoch_utc'])==(0,0,1798588080),
            'Expected fixed E50/E75 and new populations only')


def resolve(m,seed):
    require(seed in ROWS.values() and m in METHODS[1:],'Unknown frozen student')
    if seed==SEED:
        return RUNS[44 if m=='repl' else 46],m+'_e75'
    return RUNS[47],f'{m}_s{seed}_e75'


def inspect(folder,parent,seed,expected_contract):
    z=read(folder/'freeze.json')
    done=read(folder/'source/complete.json')
    c=done['config']
    require(z['row']==folder.name and z['seed']==c['model_seed']==seed
            and z['base']==SOURCE_RUN and z['epoch']==75 and z['updates']==16650
            and z['parent_source']==str(parent) and z['target_reads']==0 and not z['U_truth_read']
            and done['ancestors']==[str(parent)] and done['status']=='SOURCE_FROZEN'
            and done['updates']==5550 and not done['target_access'] and not done['U_truth_read']
            and done['head_fit_updates']==0 and c['open_extension']==folder.name
            and read(done['source_contract'])==expected_contract,'Mismatched E75 source')
    return z


def load_tail(reader,folder,parent):
    p=torch.load(folder/'source/final_ssdg.pth',map_location='cpu',weights_only=False)
    require(p['run_id']==folder.parent.name and p['candidate_id']==folder.name
            and p['epoch']==25 and p['args']['baseline_ckpt']==str(parent/'final_ssdg.pth'),
            'Wrong E75 checkpoint')
    prefix='id_backbone.encoder.'
    reader.load_state_dict({k[len(prefix):]:v for k,v in p['model'].items()
                            if k.startswith(prefix)},strict=True)
    reader.eval().requires_grad_(False)


def output(row):
    release=Path.cwd()
    return release.parents[1]/'runs'/release.name.removesuffix('-release')/row


@torch.no_grad()
def predict(row):
    start=perf_counter()
    seed=ROWS[row]
    out=output(row)
    out.mkdir()
    project=Path.cwd().parents[1]
    rt,contract,files=ground_context(project)
    parent=project/'runs'/SOURCE_RUN/'F'/f'main_split-repl-shuffled_time-3view-s{seed}'/'source'
    rt['PAMF_sources']={str(seed):str(parent)}
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=frozen(rt,contract,'cuda:0',seed=seed,training_runtime=True)
    x,order,_,_=source_rows(files,contract,'L_s')
    samples=x[order.ravel()]
    z,_=native_features(reader,samples)
    tau=threshold(array(z).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,flush=True)
    thresholds={'E50':tau}
    sources={'E50':str(parent)}
    folders={}
    for m in METHODS[1:]:
        run,name=resolve(m,seed)
        folder=project/'runs'/run/name
        info=inspect(folder,parent,seed,contract)
        require(abs(info['initial_tau']-tau)<1.e-6,'Original L calibration changed')
        folders[m]=folder
        sources[m]=str(folder)
        thresholds[m]=info['thresholds']['native' if m=='repl' else 'open']
        if m!='repl':
            thresholds[m+'_native']=info['thresholds']['native']
    write(out/'freeze.json',dict(seed=seed,sources=sources,thresholds=thresholds,updates=0,
                                  target_reads=0,U_truth_read=False,populations=POPULATIONS))
    packets={}
    for sd in POPULATIONS:
        after,before=synthetic.synthesize(sd,'blend',True,return_clean=True)
        packets[sd]=np.concatenate([after.reshape(-1,2,256),before.reshape(-1,2,256)])
        print('RADIOS',row,sd,round(perf_counter()-start,1),flush=True)
    for m in METHODS:
        if m!='E50':
            load_tail(reader,folders[m],parent)
        for sd,iq in packets.items():
            if m in ('E50','repl'):
                z,_=native_features(reader,iq)
                fields={m:z}
            else:
                z,v,_=reference_open.extract(reader,iq,m)
                fields={m:v,m+'_native':z}
            for field,values in fields.items():
                with (out/f'{field}_{sd}.npy').open('xb') as f:
                    np.save(f,array(values).reshape(2,6,36,11,160))
        print('FROZEN_PREDICTION',row,m,round(perf_counter()-start,1),flush=True)
    write(out/'predicted.json',dict(row=row,fields=list(thresholds),populations=POPULATIONS,
                                    seconds=perf_counter()-start,updates=0))


def score(row):
    out=output(row)
    info=read(out/'freeze.json')
    pred=read(out/'predicted.json')
    require(pred['row']==row and info['seed']==ROWS[row] and pred['populations']==POPULATIONS
            and pred['fields']==list(info['thresholds']) and len(pred['fields'])==8,
            'Incomplete paired predictions')
    results=[]
    for m,tau in info['thresholds'].items():
        for sd in POPULATIONS:
            x=np.load(out/f'{m}_{sd}.npy',allow_pickle=False)
            require(x.shape==(2,6,36,11,160),'Missing matched propagation pair')
            for phase,z in zip(('after','before'),x):
                metrics=synthetic.score_features(z,tau,sd)
                results.append(dict(seed=ROWS[row],method=m,population=sd,phase=phase,
                                    threshold=tau,**metrics))
    write(out/'complete.json',dict(row=row,results=results))
    print('SCORED',row,len(results),flush=True)


if __name__=='__main__':
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])

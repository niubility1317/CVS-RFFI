"""Fit transferable PAMF geometry using the matched, strict four-class source reader only."""
import os
from pathlib import Path
import sys
from time import perf_counter

import torch
from torch.nn import functional as F
import numpy as np

from .strict import fit_map, fold_ids
from .worker import array, extract, SCENES
from .metrics import threshold
from .scratch import build_model
from .source import SEED, STEPS, read, write, require, source_rows, ground_context, simulate
from .model import FOLDS

PARENT='20261229-phase1-pamf-scratch-wisig-m6-r04'


def check_parent(p,row,held,seen):
    require(p['row']==row and p['init']=='scratch' and p['prior_checkpoint_reads']==0 and
            p['seed']==SEED and p['trained']==seen and p['held']==list(held)
            and p['rx_train']==[1,3,4,6] and p['rx_held']==8 and p['observations']==3360
            and p['epochs']==20 and p['updates']==720 and p['U_reads']==p['target_reads']==0,
            'Incompatible strict parent')


def fit_stats(z):
    require(z.shape==(3360,160) and bool(torch.isfinite(z).all()),'Only four L devices on 12 training domains')
    x = F.normalize(z,dim=-1).reshape(12,4,70,160).double()
    cell = x.mean(2)
    center = cell.mean((0,1))
    # First remove the TX mean. A direction must recur across devices to influence this average.
    effects = (cell-cell.mean(0,keepdim=True)).mean(1)
    _,values,vh = torch.linalg.svd(effects,full_matrices=False)
    return dict(center=center.float(),basis=vh[:8].contiguous().float(),singular=values.float())


def shifted(z,stats):
    x = F.normalize(z,dim=-1)
    q = stats['basis']
    def shrink(a):
        return F.normalize(a-.75*((a @ q.T) @ q),dim=-1)
    residual = x-stats['center']
    return dict(native=x,center=F.normalize(residual,dim=-1),rx=shrink(x),center_rx=shrink(residual))


@torch.no_grad()
def encode(parts,z,stats,maps):
    values = shifted(z,stats)
    combined = torch.cat((parts,values['center']),1)
    values.update({key:net(combined) for key,net in maps.items()})
    values['native']=z
    return {k:array(v) for k,v in values.items()}


def run(row,subspaces=False):
    mode,fold = row.split('_')
    if subspaces:
        from . import subspaces as split
        parent_run = split.PARENTS[mode]
    else:
        require(mode in ('ce','pair'),'Wrong strict comparison')
        parent_run = PARENT
    require(fold!='full','Expected held devices')
    root = Path.cwd()
    project = root.parents[1]
    run = project/'runs'/root.name.removesuffix('-release')
    out = run/row
    out.mkdir()
    tic = perf_counter()
    cfg = read('configs/pamf_transfer_11.json' if subspaces else 'configs/pamf_transfer_06.json')
    parent_ok = cfg['parents']==split.PARENTS if subspaces else cfg['source_run']==PARENT
    require(parent_ok and cfg['run_id']==run.name,'Wrong source version')
    rt,c,files=ground_context(project)
    x,order,_,_=source_rows(files,c,'L_s')
    held=FOLDS[fold]
    seen,ix=fold_ids(order,held)
    parent=project/'runs'/parent_run/row
    prior=read(parent/'freeze.json')
    check_parent(prior,row,held,seen)
    torch.manual_seed(SEED)
    reader=build_model(dict(base_release=rt['phase1_release'],frozen_sources=rt['frozen_sources']),SEED).cuda()
    torch.set_num_threads(1)
    sys.path.insert(0,str(root/'code'))
    reader.load_state_dict(torch.load(parent/'source.pt',weights_only=True,map_location='cuda:0'),strict=True)
    reader.eval().requires_grad_(False)
    parts,z,_=extract(reader,x[ix.ravel()],True)
    require(abs(threshold(array(z).reshape(12,4,70,160))-prior['thresholds']['native'])<1e-5,
            'Replayed native score does not match the source training configuration')
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),flush=True)
    stats=split.fit(parts,z,reader) if subspaces else fit_stats(z)
    file=out/'statistics.pt'
    with file.open('xb') as f:
        torch.save(stats,f)
    stats=torch.load(file,weights_only=True,map_location='cuda:0')
    if subspaces:
        def transform(a,b):
            return split.encode(a,b,stats)
        info=dict(source_run=parent_run,init='strict_subspaces',map_updates=0,params=0)
    else:
        centered=shifted(z,stats)['center']
        maps,loss={},{}
        for key,variant in (('learned','contract'),('learnedv','contractv')):
            maps[key],loss[key]=fit_map(variant,parts,centered,out)
            print('MAP_FROZEN',row,key,loss[key][-1]['loss'],flush=True)
        def transform(a,b):
            return encode(a,b,stats,maps)
        info=dict(source_run=parent_run,init='exact_r04',map_updates=STEPS,map_loss=loss,
                  params=2560,center_norm=float(stats['center'].norm()),singular=stats['singular'].tolist())
    thresholds={k:threshold(v.reshape(12,4,70,-1)) for k,v in transform(parts,z).items()}
    write(out/'freeze.json',dict(row=row,seed=SEED,trained=seen,held=held,rx_train=[1,3,4,6],rx_held=8,
        prior_checkpoint_reads=1,observations=3360,epochs=0,updates=0,thresholds=thresholds,
        weight_bytes=file.stat().st_size,train_s=perf_counter()-tic,U_reads=0,target_reads=0,**info))
    print('FROZEN',row,round(perf_counter()-tic,2),flush=True)
    v,order,rx,day=source_rows(files,c,'V')
    records=[]
    for scene in SCENES:
        n=300 if scene=='clean' else 20
        ids=order[:,:,:n].ravel()
        iq=v[ids] if scene=='clean' else simulate(v,ids,rx,day,c['role_ids']['V'],scene)
        parts,z,logits=extract(reader,iq,True)
        fields=transform(parts,z)
        with (out/(scene+'.npz')).open('xb') as f:
            np.savez(f,ids=np.asarray(c['role_ids']['V'])[ids],
                     pred=np.asarray(seen)[array(logits.argmax(1))],**fields)
        records.append([scene,len(ids)])
        print('SOURCE_PRED',row,scene,len(ids),round(perf_counter()-tic,2),flush=True)
    write(out/'predicted.json',dict(row=row,views=records,validation_updates=0,default_logit_max_change=0.,
        seconds=perf_counter()-tic,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(sys.argv[1])

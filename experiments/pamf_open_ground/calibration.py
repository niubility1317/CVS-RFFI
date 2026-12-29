"""Strict matched-support calibration and reuse of completed source predictions."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from .metrics import threshold, unit, three_references
from .source import SEED, require, read, write, source_rows, ground_context

PARENTS = {"kinrand":"20261229-phase1-pamf-kin-wisig-m9-r12","proxyrx":"20261229-phase1-pamf-multirx-wisig-m12-r18"}
MODES = ('floorreal','floorproxy','floorall','floorlate')


def three_threshold(z):
    """Only training data. For each probe RX, the other three RXs supply five records."""
    if z.shape!=(12,4,70,160) or not np.isfinite(z).all():
        raise ValueError('Expected strict L_s grid only')
    x=unit(z.astype(np.float64))
    values=[]
    for e in range(12):
        for cells in three_references(e):
            ref=unit(x[cells,:,np.arange(5),:].mean(0))
            values.append((x[e,:,5:]*ref[:,None,:]).sum(-1).ravel())
    g=np.concatenate(values)
    return float(np.sort(g)[len(g)//20])


def floor_loss(x,n,mode,epoch):
    """Use a detached 5th percentile of the current real cross-domain self scores."""
    if mode not in MODES or n not in (88,96) or x.shape!=(n+24,160) or not 0<=epoch<20:
        raise ValueError('Wrong episode')
    z=F.normalize(x,dim=-1)
    real=z[:n].reshape(2,4,-1,160)
    proxy=z[n:].reshape(2,4,3,160)
    ref=F.normalize(torch.cat((real[:,:,:5].mean(2),proxy.mean(2)),dim=1),dim=-1)
    def scores(block,offset):
        s=block.flip(0).flatten(1,2)@ref.transpose(1,2)
        label=torch.arange(4,device=z.device).repeat_interleave(block.shape[2])+offset
        g=s.gather(2,label[None,:,None].expand(2,-1,1)).squeeze(2)
        b=s.masked_fill((label[:,None]==torch.arange(8,device=z.device))[None],-torch.inf).amax(-1)
        return g,b
    a,b=scores(real,0)
    c,d=scores(proxy,4)
    t=a.detach().flatten().sort().values[n//20]
    def penalty(g,other):
        return .5*(F.softplus(12*(t-g))+F.softplus(12*(other-t))).mean()
    r,p=penalty(a,b),penalty(c,d)
    extra={'floorreal':r,'floorproxy':p,'floorall':.5*(r+p),
           'floorlate':.5*(r+p) if epoch>=10 else (r+p)*0.}[mode]
    logs=torch.stack((t,r,p,((a>=t)&(b<t)).float().mean(),((c>=t)&(d<t)).float().mean(),extra))
    return extra,logs.detach()


def replay(row):
    from .centered import check_parent
    from .strict import fold_ids
    from .model import FOLDS
    from .worker import extract, array, SCENES
    from .scratch import build_model
    mode,fold=row.split('_')
    root=Path.cwd()
    project=root.parents[1]
    out=project/'runs'/root.name.removesuffix('-release')/row
    out.mkdir()
    start=perf_counter()
    rt,c,files=ground_context(project)
    x,order,_,_=source_rows(files,c,'L_s')
    held=FOLDS[fold]
    seen,ix=fold_ids(order,held)
    parent=project/'runs'/PARENTS[mode]/row
    prior=read(parent/'freeze.json')
    check_parent(prior,row,held,seen)
    require(prior.get('phase_mode') is None and prior['params']==232673,'Wrong network')
    torch.manual_seed(SEED)
    reader=build_model(dict(base_release=rt['phase1_release'],frozen_sources=rt['frozen_sources']),SEED).cuda()
    torch.set_num_threads(1)
    sys.path.insert(0,str(root/'code'))
    reader.load_state_dict(torch.load(parent/'source.pt',weights_only=True,map_location='cuda:0'),strict=True)
    reader.eval().requires_grad_(False)
    _,z,_=extract(reader,x[ix.ravel()],True)
    grid=array(z).reshape(12,4,70,160)
    require(abs(threshold(grid)-prior['thresholds']['native'])<1.e-5,'Mismatched L_s threshold')
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),flush=True)
    thresholds=dict(prior['thresholds'],three=three_threshold(grid))
    write(out/'freeze.json',dict(row=row,init='calibration_only',source_run=PARENTS[mode],
        seed=SEED,trained=seen,held=held,rx_train=[1,3,4,6],rx_held=8,observations=3360,
        prior_checkpoint_reads=1,thresholds=thresholds,updates=0,map_updates=0,epochs=0,params=232673,
        train_s=perf_counter()-start,U_reads=0,target_reads=0))
    print('FROZEN',row,round(perf_counter()-start,2),flush=True)
    prior_done=read(parent/'predicted.json')
    require(read(parent.parent/'status.json')['complete'] and prior_done['row']==row and
            prior_done['views']==[[s,27000 if s=='clean' else 1800] for s in SCENES] and
            all((parent/(s+'.npz')).is_file() for s in SCENES) and prior_done['validation_updates']==0,
            'Missing frozen reference predictions')
    write(out/'predicted.json',dict(row=row,views=prior_done['views'],source_run=PARENTS[mode],
        seconds=perf_counter()-start,validation_updates=0,default_logit_max_change=0.,
        peak_mib=torch.cuda.max_memory_reserved()/2**20))
    print('REUSED_SOURCE_PRED',row,len(SCENES),flush=True)


if __name__=='__main__':
    replay(sys.argv[1])

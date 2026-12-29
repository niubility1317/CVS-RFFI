"""Strict matched-support calibration and reuse of completed source predictions."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from . import prefix
from .metrics import threshold, unit, three_references
from .source import SEED, require, read, write, source_rows, ground_context

PARENTS = {"kinrand":"20261229-phase1-pamf-kin-wisig-m9-r12","proxyrx":"20261229-phase1-pamf-multirx-wisig-m12-r18"}
FIXED = ('fixedall','fixedreal','fixedproxy','fixedlight')
MODES = ('floorreal','floorproxy','floorall','floorlate')+FIXED+prefix.MODES


def guarded_cutoff(g,correct,old,proposal):
    # At most floor(N/100) additional correct matches may be rejected in training.
    if g.ndim!=1 or g.shape!=correct.shape or correct.dtype!=bool or not len(g):
        raise ValueError('Wrong training scores')
    scores=np.sort(g[correct])
    allowed=np.searchsorted(scores,old,side='left')+len(g)//100
    cap=scores[allowed] if allowed<len(scores) else np.inf
    return float(max(old,min(proposal,cap)))


def training_thresholds(z,old):
    """A probe can only use five cells from the three other training receivers."""
    if z.shape!=(12,4,70,160) or not np.isfinite(z).all():
        raise ValueError('Expected strict L_s grid only')
    x=unit(z.astype(np.float64))
    values=[]
    hits=[]
    for e in range(12):
        for cells in three_references(e):
            ref=unit(x[cells,:,np.arange(5),:].mean(0))
            g=(x[e,:,5:]*ref[:,None,:]).sum(-1)
            s=x[e,:,5:]@ref.T
            best=np.where(np.eye(4,dtype=bool)[:,None,:],-np.inf,s).max(-1)
            values.append(g.ravel())
            hits.append((g>best).ravel())
    g=np.concatenate(values)
    correct=np.concatenate(hits)
    proposed=float(np.sort(g)[len(g)//20])
    guarded=guarded_cutoff(g,correct,old,proposed)
    def lost(t):
        return int(np.count_nonzero(correct&(g<t)))
    return dict(three=proposed,guarded=guarded),dict(n=len(g),correct=int(correct.sum()),
                old_loss=lost(old),proposed_loss=lost(proposed),guarded_loss=lost(guarded))


def three_threshold(z):
    return training_thresholds(z,-1.)[0]['three']


def floor_loss(x,n,mode,epoch,anchor=None):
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
        others=s.masked_fill((label[:,None]==torch.arange(8,device=z.device))[None],-torch.inf)
        return g,others.amax(-1),others
    a,b,real_others=scores(real,0)
    c,d,_=scores(proxy,4)
    current=a.detach().flatten().sort().values[n//20]
    t=current
    if mode in FIXED+prefix.MODES and epoch>=10:
        if anchor is None or not -1.<=anchor<=1.:
            raise ValueError('Missing frozen tenth-epoch anchor')
        t=current.new_tensor(anchor)
    def penalty(g,other):
        return .5*(F.softplus(12*(t-g))+F.softplus(12*(other-t))).mean()
    r,p=penalty(a,b),penalty(c,d)
    if mode in prefix.HEADS:
        mode='newneg' if mode in ('headneg','flatjoint','peakjoint') else 'samebase'
    if mode in prefix.MODES:
        old=penalty(a,real_others[:,:,:4].amax(-1))
        new=penalty(a,real_others[:,:,4:].amax(-1))
        extra={'samebase':(r+p)*0.,'samereal':r,'oldneg':old,'newneg':new,
               'splitneg':.5*(old+new)}[mode] if epoch>=10 else (r+p)*0.
    elif mode in FIXED:
        extra={'fixedall':.5*(r+p),'fixedreal':r,'fixedproxy':p,'fixedlight':.125*(r+p)}[mode]
        if epoch<10:
            extra=(r+p)*0.
    else:
        extra={'floorreal':r,'floorproxy':p,'floorall':.5*(r+p),
               'floorlate':.5*(r+p) if epoch>=10 else (r+p)*0.}[mode]
    logs=torch.stack((current,r,p,((a>=t)&(b<t)).float().mean(),((c>=t)&(d<t)).float().mean(),extra))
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
    extra,calibration_stats=training_thresholds(grid,prior['thresholds']['native'])
    thresholds=dict(prior['thresholds'],**extra)
    write(out/'freeze.json',dict(row=row,init='calibration_only',source_run=PARENTS[mode],
        seed=SEED,trained=seen,held=held,rx_train=[1,3,4,6],rx_held=8,observations=3360,
        prior_checkpoint_reads=1,thresholds=thresholds,calibration_stats=calibration_stats,updates=0,map_updates=0,epochs=0,params=232673,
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

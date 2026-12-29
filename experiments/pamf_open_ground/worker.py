"""One source-only paired arm. Freeze the model before opening the single V pool."""
import os
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import torch

from .model import Fingerprint, FOLDS, MODES, ANCHORED, NAMES, WIDTHS, capture, objective
from .source import SEED, STEPS, SOURCE_RUN, ground_context, frozen, source_rows, simulate, require, write
from .metrics import threshold

SCENES = ('clean','practical_high','practical_mid','practical_low_suburban',
          'practical_high_urban','practical_mid_urban','practical_low_urban')


def array(x):
    return np.from_dlpack(x.detach().cpu()).copy()


def tensor(x):
    return torch.utils.dlpack.from_dlpack(np.array(x,copy=True,order='C')).to('cuda:0')


def episodes(n,domains=15):
    rng = np.random.default_rng(SEED+1)
    order = np.stack([[rng.permutation(70) for _ in range(n)] for _ in range(domains)])
    for step in range(STEPS):
        d = step%domains
        r,t = divmod(d,3)
        e = ((r+int(rng.integers(1,domains//3)))%(domains//3))*3+(t+int(rng.integers(1,3)))%3
        j = 5*((step//domains)%14)
        yield d,e,order[d,:,j:j+5],np.stack([rng.choice(70,5,replace=False) for _ in range(n)]),tuple(
            int(v) for v in rng.choice(n,2,replace=False))


@torch.no_grad()
def extract(reader, iq, check=False):
    batches = []
    for start in range(0,len(iq),128):
        x = tensor(iq[start:start+128])
        parts,z,logits = capture(reader,x)
        if check:
            original = reader.classify_features(reader.features(x))
            require(torch.equal(original,logits),'Original default head changed')
        batches.append((parts,z,logits))
    outputs = tuple(torch.cat(g) for g in zip(*batches))
    require(all(bool(torch.isfinite(v).all()) for v in outputs),'Nonfinite F output')
    return outputs


def unpack(parts,z,net,extra):
    features = torch.cat((parts,torch.nn.functional.normalize(z,dim=1)),1) if net.mode in ANCHORED else parts
    result = {'fp':net(features)}
    if extra:
        result.update(native=z, **dict(zip(NAMES,parts.split(WIDTHS,-1))))
    return {k:array(v) for k,v in result.items()}


def run(row):
    mode,fold = row.split('_')
    require(mode in MODES+ANCHORED and fold in FOLDS,'Unknown source trial')
    held = FOLDS[fold]
    seen = [i for i in range(6) if i not in held]
    n = len(seen)
    root = Path.cwd()
    run = root.parents[1]/'runs'/root.name.removesuffix('-release')
    out = run/row
    out.mkdir()
    tic = perf_counter()
    print('BEGIN',row,os.getpid(),os.environ['CUDA_VISIBLE_DEVICES'],flush=True)
    rt,c,files = ground_context(root.parents[1])
    reader = frozen(rt,c,'cuda:0')
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.manual_seed(SEED)
    net = Fingerprint(mode).cuda()
    smoke,z_smoke,_ = extract(reader,np.random.default_rng(9).normal(size=(3,2,256)).astype('f'),True)
    if mode in ANCHORED:
        smoke = torch.cat((smoke,torch.nn.functional.normalize(z_smoke,dim=1)),1)
    require(bool(torch.isfinite(net(smoke)).all()),'Smoke failed')
    print('NO_QUERY_SMOKE_PASS',row,flush=True)
    x,order,_,_ = source_rows(files,c,'L_s')
    ix = order[:,seen,:].ravel()
    a,z,_ = extract(reader,x[ix])
    features = torch.cat((a,torch.nn.functional.normalize(z,dim=1)),1) if mode in ANCHORED else a
    grid = features.reshape(15,n,70,-1)
    print('TRAIN_INPUT',row,tuple(grid.shape),flush=True)
    opt = torch.optim.AdamW(net.parameters(),lr=.002,weight_decay=.001)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt,STEPS)
    tx = torch.arange(n,device='cuda:0')[:,None]
    history = []
    for step,(d,e,i,j,parents) in enumerate(episodes(n),1):
        pair = torch.stack([grid[d,tx,tensor(i)],grid[e,tx,tensor(j)]])
        loss,metric,risk = objective(net,pair,mode,parents)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(),5.,error_if_nonfinite=True)
        opt.step()
        schedule.step()
        if step==1 or step%105==0:
            report = dict(step=step,loss=float(loss.detach()),metric=float(metric.detach()),rank=float(risk.detach()))
            history.append(report)
            print('TRAIN',row,report,flush=True)
    net.eval().requires_grad_(False)
    file = out/'fingerprint.pt'
    with file.open('xb') as handle:
        torch.save(net.state_dict(),handle)
    restored = Fingerprint(mode).cuda()
    restored.load_state_dict(torch.load(file,map_location='cuda:0',weights_only=True),strict=True)
    restored.eval().requires_grad_(False)
    require(torch.equal(net(smoke),restored(smoke)),'Frozen readout mismatch')
    extra = mode in ('metric','time','tangent')
    thresholds = {k:threshold(v.reshape(15,n,70,-1)) for k,v in unpack(a,z,restored,extra).items()}
    train_s = perf_counter()-tic
    write(out/'freeze.json',dict(row=row,seed=SEED,mode=mode,held=held,trained=seen,
          frozen_backbone_classes=6,base=SOURCE_RUN,observations=len(ix),updates=STEPS,
          history=history,weight_bytes=file.stat().st_size,params=sum(v.numel() for v in net.parameters()),
          thresholds=thresholds,train_s=train_s,U_reads=0,target_reads=0,base_updates=0))
    print('FROZEN',row,train_s,flush=True)
    v,order,rx,day = source_rows(files,c,'V')
    records = []
    for scene in SCENES:
        count = 300 if scene=='clean' else 20
        ids = order[:,:,:count].ravel()
        iq = v[ids] if scene=='clean' else simulate(v,ids,rx,day,c['role_ids']['V'],scene)
        parts,original,logits = extract(reader,iq,True)
        fields = unpack(parts,original,restored,extra and scene=='clean')
        if mode=='tangent' and scene!='clean':
            fields['native']=array(original)
        with (out/(scene+'.npz')).open('xb') as f:
            np.savez(f,ids=np.asarray(c['role_ids']['V'])[ids],pred=array(logits.argmax(1)),**fields)
        records.append([scene,len(ids)])
        print('SOURCE_PRED',row,scene,len(ids),round(perf_counter()-tic,2),flush=True)
    write(out/'predicted.json',dict(row=row,views=records,validation_updates=0,default_logit_max_change=0.,
        seconds=perf_counter()-tic,gpu=os.environ['CUDA_VISIBLE_DEVICES'],
        peak_mib=torch.cuda.max_memory_reserved()/2**20))


if __name__=='__main__':
    run(sys.argv[1])

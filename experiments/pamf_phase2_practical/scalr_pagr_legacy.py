"""Frozen PAGR-Net PGT2 diagnostics with the historical uncorrected WiSig window."""
import argparse
from functools import partial
from pathlib import Path
import sys

import numpy as np

from .io import read,require
from .scalr_pilot import _freeze
from .scalr_shared_run import context,mapping,bindings
from .scalr_dura_pair import run_mapped,verify

MODULE='experiments.pamf_phase2_practical.scalr_pagr_legacy'
ROUTES=('PGT2','S0Q0','PGT2_F','PGT2_W')
PGT_RUN='20261223-phase1-pagr-lcf-gains-wisig-lora-m96-r01'
LEGACY='20261029-phase2-threepool-episodes-s2026102901-r01'


def check(cfg):
    require(cfg['solver']=='pagr_legacy' and cfg['scope']=='EXPOSED_HISTORICAL_DIAGNOSTIC_ONLY'
            and cfg['seed']==2026092701 and cfg['shots']==5 and cfg['sessions']==[0,5,10,20]
            and cfg['paths']==['LEGACY'] and tuple(cfg['arms'])==ROUTES
            and cfg['pagr_run']==PGT_RUN and cfg['recipe']==['PGD0',1.04,1.,2.25,.25]
            and cfg['source_data']==LEGACY and cfg['alignment']==dict(
                version='historical-wisig-residual-uncompensated',fs_hz=25000000,common_delay=24,
                upstream_removed=0,window=[0,256]),'Expected PGT2 and uncorrected WiSig')
    expected=[('P01','MIX03',rx,a) for a in ROUTES for rx in ('1-1','14-7')]
    rows=cfg['units']
    require([(u['pool'],u['episode'],u['rx'],u['arm']) for u in rows]==expected
            and all(len(set(u['splits']))==len(u['splits'])==4 and u['splits']==rows[i%2]['splits']
                    for i,u in enumerate(rows)),'Missing route or unpaired split')


def bind(cfg,rt,root,u):
    require(Path(rt['data_root']).name==LEGACY,'Unexpected input cache')
    cap,cid=bindings(cfg,rt,u)
    meta=read(cap/'manifest.json')
    require('alignment' not in meta and meta['channel']['fs_hz']==25000000 and
            meta['channel']['mode']=='post_sync' and meta['channel']['route']=='residual'
            and not meta['channel']['equalization_enabled'],'Expected original received IQ')
    return cap,cid


def load_pgt2(cfg,rt,device,*,aligned_run=None):
    import torch
    project=Path(rt['project'])
    d=project/'runs'/(aligned_run or PGT_RUN)/'wisig/PGT2'
    meta=read(d/'frozen.json')
    require(meta['key']=='PGT2' and meta['side']=='wisig' and meta['parent_key']=='LCF1'
            and meta['center']=='C0' and meta['recipe']==cfg['recipe'] and meta['steps']==4800
            and meta['calibration_count']==62400 and meta['target_reads']==meta['U_label_reads']==0
            and not meta['f_updated'],'Wrong PGT2 origin')
    if aligned_run:
        require(meta['crop']==[24,280] and meta['teacher_crop']==[0,256] and
                meta['timing_target']==[8,-8],'Expected retrained aligned PGT2')
    else:
        require('crop' not in meta,'Unexpected crop on original PGT2')
    # Use the published inference constructor and WiSig state only.
    sys.path.insert(0,str(project/'releases'/(PGT_RUN+'-release')))
    from pagr_edit_balance import EditBalance
    net=EditBalance('PGT2',256)
    net.load_state_dict(torch.load(d/'final.pt',map_location='cpu',weights_only=True),strict=True)
    require(list(net.recipe)==meta['recipe'] and sum(p.numel() for p in net.parameters())==559019,
            'Incorrect packet gain settings')
    return net.to(device).eval().requires_grad_(False)


def restore(net,iq,batch):
    import torch
    from .fast_transfer import to_tensor,to_numpy
    require(net is not None and list(net.recipe)==['PGD0',1.04,1.,2.25,.25]
            and iq.dtype==np.float32 and iq.shape[1:]==(2,256),'Expected PGT2 and native IQ')
    device=next(net.parameters()).device
    result=[]
    with torch.no_grad():
        for i in range(0,len(iq),batch):
            x=to_tensor(iq[i:i+batch],device,np.float32)
            y=net(torch.complex(x[:,0],x[:,1]))
            require(y.dtype==torch.complex64 and y.shape==x[:,0].shape,'Bad restored IQ')
            result.append(to_numpy(torch.stack((y.real,y.imag),1),np.float32))
    out=np.concatenate(result)
    require(np.isfinite(out).all(),'Nonfinite PGT2 output')
    return out


def encode(reader,bridge,net,columns,iq,batch,*,path,include_wave):
    require(path in ROUTES and include_wave and (net is None)==(path=='S0Q0'),'Unexpected feature path')
    restored=iq if net is None else restore(net,iq,batch)
    neural=restored if path in ('PGT2','PGT2_F') else iq
    physical=restored if path in ('PGT2','PGT2_W') else iq
    # All four arms have the SAME native projection, with no restoration-specific CCA.
    f=mapping(reader,bridge,None,columns,neural,batch,include_wave=False)
    f['observed_iq']=physical
    return f


def predict(cfg,rt,root,index):
    import torch
    u=cfg['units'][index]
    arm=u['arm']
    reader,bridge,rule=_freeze(cfg,rt)
    net=None if arm=='S0Q0' else load_pgt2(cfg,rt,'cuda:0')
    if net is not None:
        probe=np.random.default_rng(0).normal(size=(2,2,256)).astype(np.float32)
        x=restore(net,probe,2)
        require(np.allclose(x[:1],restore(net,probe[:1],1),atol=.001,rtol=.001),'Cross-packet coupling')
        print('PGT2_SMOKE_PASS',index,flush=True)
    models=[reader] if net is None else [reader,net]
    before=[[a.clone() for a in model.state_dict().values()] for model in models]
    run_mapped(cfg,rt,root,u,arm,reader,bridge,rule,net,bind,partial(encode,path=arm))
    for model,frozen in zip(models,before,strict=True):
        require(all(torch.equal(a,b) for a,b in zip(model.state_dict().values(),frozen,strict=True)),
                'Model changed')


def panel(cfg):
    return dict(cfg,units=cfg['units'][:2])


def verify_rows(cfg,rt,root):
    verify(panel(cfg),rt,root,bind=bind)


def main():
    p=argparse.ArgumentParser()
    p.add_argument('op',choices=['launch','predict','score'])
    p.add_argument('--config',required=True)
    p.add_argument('--index',type=int)
    p.add_argument('--path')
    args=p.parse_args()
    cfg,rt,root=context(args.config)
    check(cfg)
    if args.op=='launch':
        from .scalr_shared_dispatch import launch
        launch(args.config,module=MODULE,verify_rows=verify_rows)
    elif args.op=='predict':
        require(args.path=='LEGACY' and 0<=args.index<len(cfg['units']),'Unexpected worker')
        predict(cfg,rt,root,args.index)
    else:
        from .scalr_dura_score import score
        score(panel(cfg),rt,root,capsule_root=Path(rt['data_root']),full_route='PGT2')


if __name__=='__main__':
    main()

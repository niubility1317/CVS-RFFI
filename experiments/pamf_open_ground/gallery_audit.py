"""Source V only. Score the same real and proxy radios on both sides of registration."""
from pathlib import Path
import os
import sys
from time import perf_counter

import numpy as np
import torch

from . import outsiders, reference_open, virtual
from .source import SEED, SOURCE_RUN, read, write, require, frozen, ground_context, source_rows, simulate
from .new_population import output, inspect, load_tail
from .reinforce import native_features
from .worker import array, SCENES
from .metrics import evaluate, unit, threshold

PROFILE=2026123051
DONOR=2026123151
REGISTER=2026123251
PARENTS={'E50':'20261229-phase1-pamf-transfer-wisig-m16-r03/tangent_full',
         'repl_e75':'20261229-phase1-pamf-e75-long-open-wisig-m8-r44/repl_e75',
         'p60b_e75':'20261230-phase1-pamf-e75-real-protection-wisig-m8-r46/p60b_e75'}
R50='20261230-phase1-pamf-wisig-negative-volume-m8-r50'
GROUPS={'gallery_reference':['E50','repl_e75','p60b_e75','mix0_e75'],
        'gallery_count':['ex6_e75','ex108_e75','ex432_e75','ex864_e75'],
        'gallery_weight':['few432_e75','push432_e75','safe432_e75']}
ROWS=list(GROUPS)
PARENTS.update({m:R50+'/'+m for arms in GROUPS.values() for m in arms if m not in PARENTS})


def validate(cfg):
    require(cfg['groups']==GROUPS and cfg['rows']==list(GROUPS) and cfg['parents']==PARENTS and
            cfg['source_run']==SOURCE_RUN and cfg['epochs']==cfg['steps']==0 and cfg['role']=='V'
            and cfg['seeds']==[PROFILE,DONOR,REGISTER] and cfg['model_seed']==SEED,
            'Expected the source-only registration comparison')


def displacement(clean, *, response=None):
    # V geometry is used solely to generate the paired V probes, never transferred to L.
    cell=virtual.normalize(torch.complex(clean[...,0,:],clean[...,1,:])).mean(2)
    center=cell.mean(1)
    k,code=outsiders.profiles(90,PROFILE) if response is None else response
    bins=torch.tensor(k.tolist(),device=clean.device)
    t=torch.arange(200,device=clean.device)
    phase=t[:,None]*bins[None,:]*(2*torch.pi/80.)
    basis=torch.polar(torch.ones_like(phase),phase)
    window=(torch.minimum(t,199-t)/20.).clamp(max=1)
    tones=center[:,20:180]@basis[20:180].conj()/160
    offsets=(cell-center[:,None])[:,:,20:180]@basis[20:180].conj()/160
    scale=((offsets@basis.T)*window).abs().square().sum(-1).div(256).mean().sqrt()
    shape=torch.utils.dlpack.from_dlpack(code.astype(np.complex64)).to(clean.device)
    delta=scale*virtual.normalize(torch.nn.functional.pad((shape[None]*tones[:,None]@basis.T)*window,(0,56)))
    require(float(scale)>1.e-7 and bool(torch.isfinite(delta).all()),'Bad V profile')
    return delta


def radios(x,order,rx,day,ids):
    require(order.shape==(15,6,300) and len(x)==len(ids)==27000,'Use only single V')
    # The published six real centers and queries use positions [0,20).
    ix=order[:,:,20:110].ravel()
    rng=np.random.default_rng(DONOR)
    donors=torch.tensor(np.stack([rng.permutation(540) for _ in range(15)]).tolist(),device='cuda')
    packets=[]
    for sc in SCENES:
        iq=x[ix] if sc=='clean' else simulate(x,ix,rx,day,ids,sc)
        batch=torch.utils.dlpack.from_dlpack(np.ascontiguousarray(iq)).cuda().reshape(15,6,90,2,256)
        if sc=='clean':
            delta=displacement(batch)
        obs=virtual.normalize(torch.complex(batch[...,0,:],batch[...,1,:]))
        cell=obs.mean(2)
        center=cell.mean(1,keepdim=True)
        noise=(obs-cell[:,:,None]).flatten(1,2)
        noise=noise[torch.arange(15,device='cuda')[:,None],donors].reshape(15,90,6,256)
        parent=torch.arange(90,device='cuda')%6
        base=center+.75*(cell[:,parent]-center)+delta
        y=virtual.normalize(base[:,:,None]+noise)
        packets.append(array(torch.stack((y.real,y.imag),dim=-2)).reshape(-1,2,256))
    return np.concatenate(packets)


@torch.no_grad()
def predict(row):
    begin=perf_counter()
    project=Path.cwd().parents[1]
    out=output(row)
    out.mkdir()
    rt,c,files=ground_context(project)
    parent=Path(rt['PAMF_sources'][str(SEED)])
    torch.set_num_threads(1)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    reader=frozen(rt,c,'cuda:0',seed=SEED,training_runtime=True)
    x,order,_,_=source_rows(files,c,'L_s')
    z,_=native_features(reader,x[order.ravel()])
    tau=threshold(array(z).reshape(15,6,70,160))
    print('CHECKPOINT_SMOKE_PASS',row,os.getpid(),tau,flush=True)
    paths={m:project/'runs'/PARENTS[m] for m in GROUPS[row]}
    metadata={}
    for m,folder in paths.items():
        if m=='E50':
            require(list(paths)[0]=='E50' and abs(read(folder/'freeze.json')['thresholds']['native']-tau)<1.e-6,
                    'Wrong original frozen calibration')
            metadata[m]=dict(field='native',tau=tau)
        else:
            info=inspect(folder,parent,SEED,c)
            key='native' if m=='repl_e75' else 'open'
            require(abs(info['initial_tau']-tau)<1.e-6 and folder.name==m,'Wrong E50 pairing')
            metadata[m]=dict(field=key,tau=info['thresholds'][key])
    write(out/'freeze.json',dict(row=row,seed=SEED,models=metadata,target_reads=0,updates=0))
    iq=radios(*source_rows(files,c,'V'),c['role_ids']['V'])
    for m in GROUPS[row]:
        if m!='E50':
            load_tail(reader,paths[m],parent)
        if metadata[m]['field']=='open':
            _,v,_=reference_open.extract(reader,iq,'p60b')
        else:
            v,_=native_features(reader,iq)
        with (out/(m+'.npy')).open('xb') as f:
            np.save(f,array(v).reshape(7,15,15,6,6,160))
        print('FROZEN_PREDICTION',row,m,round(perf_counter()-begin,1),flush=True)
    write(out/'predicted.json',dict(row=row,models=list(paths),updates=0,seconds=perf_counter()-begin))


def metrics(center,known,outside,tau):
    # Leading dimensions are direction, gallery draw and then query device.
    sim=known@center.swapaxes(-1,-2)
    best=sim.max(-1)
    g=sim.diagonal(axis1=-2,axis2=-1)
    neg=(outside@center.swapaxes(-1,-2)).max(-1)
    unique=(g>=tau)&((sim>=tau).sum(-1)==1)
    credit=(best==g)/(sim==best[...,None]).sum(-1)
    gap=best[...,None]-neg[...,None,:]
    wins=((gap>0)+.5*(gap==0)).mean(-1)
    return dict(S=float(unique.mean()),auc=float(wins.mean()),oscr=float((wins*credit).mean()),
                R=float((neg<tau).mean()),A=float((credit*(best>=tau)).mean()),
                closed6=float(credit.mean()),loss=float((credit*(best<tau)).mean()),
                correct_score=float(g.mean()),outsider_score=float(neg.mean()))


def gallery(real,proxy,tau):
    a,b=np.array([(i,j) for i in range(15) for j in range(15) if i//3!=j//3 and i%3!=j%3]).T
    r=unit(real.astype(np.float64))
    v=unit(proxy.astype(np.float64))
    # All 15 real query positions are paired with the corresponding proxy sextets.
    rc=unit(r[:,:,:5].mean(2))[a,None]
    vc=unit(v[:,:,:,:5].mean(3))[a]
    rq=r[b,:,5:].swapaxes(1,2)
    vq=v[b,:,:,-1]
    require(rc.shape==(120,1,6,160) and vc.shape==rq.shape==vq.shape==(120,15,6,160),
            'Expected six pairs per gallery')
    results={'real':metrics(rc,rq,vq,tau),'reverse':metrics(vc,vq,rq,tau),
             'proxy':metrics(vc,vq,np.roll(vq,-1,axis=1),tau)}
    rng=np.random.default_rng(REGISTER)
    mask=np.stack([rng.permutation(6)<3 for _ in range(15)])[None,:,:,None]
    mixed=[]
    for side in (mask,~mask):
        mixed.append(metrics(np.where(side,rc,vc),np.where(side,rq,vq),np.where(side,vq,rq),tau))
    results['mixed']={k:(mixed[0][k]+mixed[1][k])/2 for k in mixed[0]}
    return results


def score_one(m,folder,field,radios,tau,physical):
    results=[]
    require(radios.shape==(7,15,15,6,6,160) and np.isfinite(radios).all(),'Incomplete V features')
    for i,sc in enumerate(SCENES):
        with np.load(folder/(sc+'.npz'),allow_pickle=False) as z:
            n=300 if i==0 else 20
            require(np.array_equal(physical,z['ids'].reshape(15,6,n)[:,:,:20]),'V pairing mismatch')
            current=z[field].reshape(15,6,n,160)[:,:,:20]
        if i==0:
            original=current
        for condition in (['same'] if i==0 else ['same','clean']):
            r=current.copy()
            v=radios[i].copy()
            if condition=='clean':
                r[:,:,:5]=original[:,:,:5]
                v[:,:,:,:5]=radios[0,:,:,:,:5]
            real=evaluate(r,tau,[])
            results.append(dict(method=m,scene=sc,reference=condition,task='held2',
                                **{k:real[k] for k in ('S','auc','oscr','R','A','closed4','loss','below','overlap')}))
            for task,values in gallery(r,v,tau).items():
                results.append(dict(method=m,scene=sc,reference=condition,task=task,**values))
    return results


def score(row):
    out=output(row)
    f=read(out/'freeze.json')
    pred=read(out/'predicted.json')
    require(f['row']==pred['row']==row and list(f['models'])==pred['models']==GROUPS[row],
            'Incomplete V predictions')
    project=Path.cwd().parents[1]
    _,c,files=ground_context(project)
    _,order,_,_=source_rows(files,c,'V')
    physical=np.asarray(c['role_ids']['V'])[order[:,:,:20]]
    results=[]
    for m,options in f['models'].items():
        tau=options['tau']
        folder=project/'runs'/PARENTS[m]
        radios=np.load(out/(m+'.npy'),allow_pickle=False)
        results.extend(score_one(m,folder,options['field'],radios,tau,physical))
        print('AUDITED',row,m,flush=True)
    write(out/'complete.json',dict(row=row,results=results))
    print('SCORED',row,len(results),flush=True)


if __name__=='__main__':
    (score if sys.argv[2:]==['score'] else predict)(sys.argv[1])

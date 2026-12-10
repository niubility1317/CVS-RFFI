"""Diagnostic-only paired-clean oracle for PAWR-Net IQ ranking."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import packet_same_domain_dual as dual
from . import pawr_branch_selection as route
from . import pawr_branch_selection_study as study


PARENT='20261211-phase1-pawr-packet-branch-selector-lora-wisig-s2026121217-r02'
MODES=('reference_iq','reference_shape')


def original(project,side,i):
    parent=project/'runs'/PARENT/side/side
    source,ids,rx,day,prev,d,g=study.panel(project,side,i)
    rows=dual.bench.load_npz(parent/f'panel{i}.npz')
    ref=np.concatenate((prev,np.stack((d,g),1)),axis=1)
    if (str(rows['source'])!=side or str(rows['test'])!=side or tuple(rows['modes'])!=study.NAMES or
            not np.array_equal(rows['predictions'][:,:4],ref) or
            any(not np.array_equal(rows[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Diagnostic requires the frozen native 2x2 study cohort')
    return source,ids,rx,day,ref


def load_view(path,side,scene,ids,rx,day):
    view=dual.bench.load_npz(path/f'{scene}.npz')
    if (str(view['side'])!=side or str(view['scene'])!=scene or
            any(not np.array_equal(view[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Oracle audit source input changed')
    return view['raw']


@torch.no_grad()
def predict(project,side,out,batch):
    trained,paths,_=study.load_bundle(project,project/'runs'/PARENT/side/'routing.pt')
    if trained!=side:
        raise ValueError('Oracle audit must use the identical source-trained bundle')
    for i in (0,1):
        root,ids,rx,day,ref=original(project,side,i)
        clean=load_view(root,side,'clean',ids,rx,day)
        scenes=[]
        for j,scene in enumerate(dual.bench.SCENES):
            obs=load_view(root,side,scene,ids,rx,day)
            z=[]
            for start in range(0,len(ids),batch):
                y=dual.io.arr_tensor(obs[start:start+batch],'cuda:0')
                x=dual.io.arr_tensor(clean[start:start+batch],'cuda:0')
                branches,_=paths(y)
                iq,shape=route.targets(y,x,branches)
                if not bool(iq.isfinite().all() and shape.isfinite().all()):
                    raise ValueError('Nonfinite paired-clean oracle costs')
                tie=route.waveform_order(branches)
                choice=[torch.where(a[:,0]==a[:,1],tie,a.argmin(1)) for a in (iq,shape)]
                z.append(np.asarray([a.tolist() for a in choice],dtype=np.int8))
            scenes.append(np.concatenate(z,axis=-1))
            print('PAWR_ORACLE_PROXY_FROZEN',side,i,scene,len(ids),flush=True)
        dual.bench.save_npz(out/f'panel{i}.npz',side=side,panel=i,modes=MODES,
            ids=ids,rx=rx,day=day,views=dual.bench.SCENES,choice=np.stack(scenes))


def score(project,side,out):
    rows=[]
    for i in (0,1):
        _,ids,rx,day,ref=original(project,side,i)
        a=dual.bench.load_npz(out/f'panel{i}.npz')
        c=a['choice']
        if (str(a['side'])!=side or int(a['panel'])!=i or tuple(a['modes'])!=MODES or
                tuple(a['views'])!=dual.bench.SCENES or c.shape!=(7,len(MODES),len(ids)) or
                c.min()<0 or c.max()>1 or any(
                    not np.array_equal(a[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Both oracle diagnostic panels must freeze before labels')
        rows.append((ids,rx,ref,c))
    pair=dual.packet.pair_summary
    native, options, rx=[],[],[]
    for ids,r,ref,c in rows:
        actual=ref==dual.identity.source_truth(project,side,ids,r)[None,None]
        native.append(actual[:,0])
        options.append(np.where(c==0,actual[:,2:3],actual[:,3:4]))
        rx.append(r)
    native=np.concatenate(native,-1)
    options=np.concatenate(options,-1)
    rx=np.concatenate(rx)
    result={}
    for i,k in enumerate(MODES):
        result[k]=dict(correct=options[:,i].sum(-1).tolist(),
                       native=pair(options[1:,i],native[1:],np.ones_like(native[1:]),rx))
    dual.bench.write_json(out/'combined.json',dict(side=side,result=result,scope='paired-clean oracle only'))
    print('PAWR_ORACLE_PROXY_TRUTH_LAST',side,flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('out',type=Path)
    p.add_argument('--batch',type=int,default=32)
    a=p.parse_args()
    if a.stage=='predict':
        predict(a.project,a.side,a.out,a.batch)
    else:
        score(a.project,a.side,a.out)


if __name__=='__main__':
    main()

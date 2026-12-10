"""Truth-last component diagnostic for exact source simulator effects, not inference inputs."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as base
from . import evidence_conditioned_identity as run
from . import evidence_conditioned_study as fit
from .observation_gain_exact_source_v_probe import replay_inputs


MODES=('raw','exact_remove_additive','exact_replace_action_shape','exact_replace_both')


def remove_action_shape(ground, received_noiseless, side):
    # Match gain and common phase in the receiver lattice before replacing
    # shape. WiSig retains the first 24 archived samples unmodified.
    offset=base.WISIG_DELAY if side=='wisig' else 0
    x=ground[:,:ground.shape[1]-offset]
    z=received_noiseless[:,offset:]
    cross=(x.conj()*z).sum(-1,keepdims=True)
    gain=np.sqrt((np.abs(z)**2).sum(-1,keepdims=True)/(np.abs(x)**2).sum(-1,keepdims=True).clip(1e-9))
    phase=np.where(np.abs(cross)>1e-8,cross/np.abs(cross).clip(1e-8),1.+0j)
    return np.concatenate((received_noiseless[:,:offset],gain*phase*x),axis=1).astype(np.complex64)


def isolate(ground,raw,z,side,clean):
    if clean:
        return (raw,)*4
    shaped=remove_action_shape(ground,z,side)
    action=(raw-z+shaped).astype(np.complex64)
    if side=='wisig':
        action[:,:base.WISIG_DELAY]=raw[:,:base.WISIG_DELAY]
    return raw,z,action,shaped


def render(project,side,previous,root):
    ids,rx,day=run.panel(project,side)
    ground,replay=replay_inputs(project,side,ids,rx,day)
    for scene in bench.SCENES:
        archived=bench.load_npz(previous/f'{scene}.npz')
        if scene=='clean':
            raw=z=np.asarray(ground,dtype=np.complex64)
        else:
            raw,z=(np.asarray(column,dtype=np.complex64) for column in zip(*(replay(j,scene) for j in range(len(ids))),strict=True))
        if not np.array_equal(raw,archived['raw']):
            raise ValueError('Exact counterfactual simulator must reproduce raw IQ pointwise')
        waves=isolate(np.asarray(ground,dtype=np.complex64),raw,z,side,scene=='clean')
        bench.save_npz(root/f'{scene}.npz',ids=ids,rx=rx,day=day,side=side,scene=scene,waves=np.stack(waves))
        print('COUNTERFACTUAL_IQ_READY',side,scene,len(ids),flush=True)


@torch.no_grad()
def predict(project,side,previous,root,batch):
    ids,rx,day=run.panel(project,side)
    classifier=base.reader(project,side)
    earlier=bench.load_npz(previous/'identity-prediction.npz')
    if (str(earlier['side'])!=side or tuple(earlier['scenes'])!=bench.SCENES
            or any(not np.array_equal(earlier[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))):
        raise ValueError('Expected the already frozen matching identity matrix')
    predictions=[]
    for i,scene in enumerate(bench.SCENES):
        rendered=bench.load_npz(root/f'{scene}.npz')
        if (str(rendered['side'])!=side or str(rendered['scene'])!=scene
                or any(not np.array_equal(rendered[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))):
            raise ValueError('Frozen diagnostic waveforms differ from the physical source panel')
        waves=rendered['waves']
        batch_results=[]
        for k in range(0,len(ids),batch):
            logits=[classifier(fit.arr_tensor(w[k:k+batch],'cuda:0')) for w in waves]
            if not all(t.shape[1]==base.CLASSES_PER_SIDE[side] and bool(t.isfinite().all()) for t in logits):
                raise ValueError('Expected finite frozen default head scores')
            batch_results.append(np.asarray([t.argmax(-1).tolist() for t in logits],dtype=np.int16))
        labels=np.concatenate(batch_results,axis=1)
        if not np.array_equal(labels[0],earlier['predictions'][i,0]):
            raise ValueError('Archived raw classifier control must reproduce exactly')
        predictions.append(labels)
        print('COUNTERFACTUALS_FROZEN',side,scene,len(ids),flush=True)
    bench.save_npz(root/'oracle-prediction.npz',ids=ids,rx=rx,day=day,side=side,
                   scenes=bench.SCENES,modes=MODES,predictions=np.stack(predictions))


def score(project,side,root):
    ids,rx,day=run.panel(project,side)
    frozen=bench.load_npz(root/'oracle-prediction.npz')
    predictions=frozen['predictions']
    if (str(frozen['side'])!=side or tuple(frozen['modes'])!=MODES or tuple(frozen['scenes'])!=bench.SCENES
            or any(not np.array_equal(frozen[k],v) for k,v in (('ids',ids),('rx',rx),('day',day)))
            or predictions.shape!=(7,len(MODES),len(ids)) or predictions.min()<0
            or predictions.max()>=base.CLASSES_PER_SIDE[side]):
        raise ValueError('Only a complete diagnostic prediction matrix may be scored')
    hit=predictions==base.source_truth(project,side,ids,rx)[None,None]
    output={}
    for k,mode in enumerate(MODES):
        difference=hit[:,k].astype(int)-hit[:,0].astype(int)
        output[mode]=dict(counts=hit[:,k].sum(1).tolist(),practical=int(hit[1:,k].sum()),
                          advantage=bench.paired(difference[1:].mean(0),rx),low_urban=bench.paired(difference[-1],rx))
    bench.write_json(root/'oracle-score.json',dict(side=side,n=len(ids),receiver_shape_gauge='matched common phase and power',
                                                  counterfactual_only=True,results=output))
    print('COUNTERFACTUAL_TRUTH_LAST_COMPLETE',side,len(ids),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('render','predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--previous',type=Path)
    p.add_argument('--batch',type=int,default=30)
    a=p.parse_args()
    if a.stage=='render':render(a.project,a.side,a.previous,a.root)
    elif a.stage=='predict':predict(a.project,a.side,a.previous,a.root,a.batch)
    else:score(a.project,a.side,a.root)


if __name__=='__main__': main()

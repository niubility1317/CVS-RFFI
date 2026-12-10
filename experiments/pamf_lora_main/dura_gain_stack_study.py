"""Run same-packet source ablations of frozen DURA and real-gain assemblies."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as wave
from . import conditioned_iq_recovery_identity as identity
from . import directional_iq_identity as previous
from . import evidence_conditioned_consensus as consensus
from . import evidence_conditioned_study as fit
from .observation_window_probe import CONFIG

SEED=2026121061
U_RUN={'wisig':'20261201-phase1-wisig-unified-source-coverage-s2026120369-r02',
       'lora':'20261201-phase1-lora-unified-source-coverage-s2026120361-r02'}


def panel(project,side,*,seed=SEED,exclude=None):
    earlier=[previous.panel(project,side)[0],previous.panel(project,side,'dose')[0]]
    if side=='wisig':
        earlier.append(previous.panel(project,side,'confirm')[0])
        folder=consensus.wisig_v(project)
        ids,rx,day=(consensus.load_array(folder,k) for k in ('physical_ids','rx_i','day_i'))
        if len(ids)!=27000:
            raise ValueError('Expected complete WiSig source V')
    else:
        with np.load(identity.lora_source(project)/'V_metadata.npz',allow_pickle=False) as archive:
            rx=np.asarray(identity.SOURCE)[archive['rx_i']]
            ids=archive['ids']
        day=np.full_like(ids,'unavailable')
    earlier.extend((consensus.panel(project,side)[0],consensus.earlier.panel(project,side)[0],
                    *(identity.panel(project,side,k)[0] for k in ('first','second','fresh'))))
    if exclude is not None:
        earlier.append(exclude)
    avoid=np.concatenate(earlier)
    rng=np.random.default_rng(seed)
    chosen=np.sort(np.concatenate([rng.choice(np.flatnonzero((rx==r)&~np.isin(ids,avoid)),120,replace=False)
                                   for r in np.unique(rx)]))
    if len(chosen)!=600 or len(np.unique(ids[chosen]))!=600 or np.intersect1d(ids[chosen],avoid).size:
        raise ValueError('Expected 600 new physically distinct source-V packets')
    return ids[chosen],rx[chosen],day[chosen]


def prepare(project,side,folder,selection=None):
    ids,rx,day=panel(project,side) if selection is None else selection
    if side=='wisig':
        root=consensus.wisig_v(project)
        ix=consensus.aligned_rows(ids,consensus.load_array(root,'physical_ids'))
        samples=consensus.load_array(root,'iq')[ix]
        clean=samples[:,0]+1j*samples[:,1]
        simulator=consensus.archive_channel(project/'releases'/consensus.WISIG_GENERATOR/'code'/'leo_practical'/'channel.py')
        def replay(i,s):
            return consensus.replay_wisig(clean[i],rx[i],day[i],ids[i],s,simulator)
    else:
        clean,replay=consensus.replay_inputs(project,side,ids,rx,day)
    for scene in wave.SCENES:
        raw=np.asarray(clean if scene=='clean' else [replay(i,scene)[0] for i in range(len(ids))],dtype=np.complex64)
        wave.save_npz(folder/f'{scene}.npz',side=side,scene=scene,ids=ids,rx=rx,day=day,raw=raw)
        print('STACK_HELD_READY',side,scene,len(ids),flush=True)


def source_partitions(groups,side):
    per=30 if side=='wisig' else 90
    cal=8 if side=='wisig' else 24
    rng=np.random.default_rng(SEED)
    draw=[rng.choice(np.flatnonzero(groups==g),per+cal,replace=False) for g in np.unique(groups)]
    training=np.concatenate([a[:per] for a in draw])
    validation=np.concatenate([a[per:] for a in draw])
    if (len(training),len(validation))!=(450,120) or np.intersect1d(training,validation).size:
        raise ValueError('Source-U physical partition mismatch')
    return training,validation


@torch.no_grad()
def cache_parents(parents,bank,rows,batch):
    inputs=[bank[k][rows.tolist()].to('cuda:0',dtype=torch.complex64) for k in ('clean','left','right')]
    clean=inputs[0]
    cached=[]
    for obs in inputs:
        staged=[parents.branches(chunk) for chunk in obs.split(batch)]
        cached.append(tuple(torch.cat(q) for q in zip(*staged,strict=True)))
    feats=tuple(torch.cat(q) for q in zip(*cached,strict=True))
    isclean=(torch.arange(3*len(clean),device='cuda:0')<len(clean))[:,None]
    return (*feats,clean.repeat(3,1),isclean)


def train(project,side,root,steps,batch):
    from . import dura_gain_stack as model
    torch.manual_seed(SEED)
    parents=model.Parents(project,side)
    source_path=project/'runs'/U_RUN[side]/'legal-source-pairs.pt'
    bank=torch.load(str(source_path),map_location='cpu',weights_only=True,mmap=True)
    groups=np.asarray(bank['source_group_rows'].tolist() if torch.is_tensor(bank['source_group_rows']) else bank['source_group_rows'])
    if (len(set(bank['physical_u_rows']))!=len(groups) or len(np.unique(groups))!=CONFIG[side]['groups'] or
            any(bank[k].shape!=(len(groups),CONFIG[side]['length']) or not bank[k].is_complex() for k in ('clean','left','right'))):
        raise ValueError('Original source-U waveform contract required')
    a,b=source_partitions(groups,side)
    with torch.no_grad():
        parents.check(bank['left'][b[:2].tolist()].to('cuda:0',dtype=torch.complex64))
    print('STACK_REAL_CHECKPOINT_NO_QUERY_PASS',side,flush=True)
    training=cache_parents(parents,bank,a,batch)
    print('STACK_PARENT_CACHE',side,'fit',len(training[0]),flush=True)
    validation=cache_parents(parents,bank,b,batch)
    print('STACK_PARENT_CACHE',side,'validation',len(validation[0]),flush=True)
    del parents,bank
    for mode in model.MODES:
        torch.manual_seed(SEED)
        head=model.Fusion(side,mode).cuda()
        optimizer=torch.optim.AdamW(head.parameters(),lr=.0015,weight_decay=.002)
        schedule=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.00015)
        def loss(data,ix):
            items=[q[ix] for q in data]
            parent=items[2] if side=='lora' and mode=='agreement' else items[1]
            return model.objective(head(*items[:6]),parent,items[0],*items[6:])
        best,step_best,state=float('inf'),None,None
        for step in range(1,steps+1):
            idx=torch.randint(len(training[0]),(batch,),device='cuda:0')
            optimizer.zero_grad(set_to_none=True)
            value=loss(training,idx)
            if not torch.isfinite(value):
                raise FloatingPointError(mode)
            value.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(),3.)
            optimizer.step()
            schedule.step()
            if step==1 or step%100==0 or step==steps:
                with torch.no_grad():
                    groups=torch.arange(len(validation[0]),device='cuda:0').split(batch)
                    check=sum(float(loss(validation,ix))*len(ix) for ix in groups)/len(validation[0])
                if check<best:
                    best,step_best,state=check,step,{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
                print('STACK_FIT',side,mode,step,steps,float(value),check,flush=True)
        info=dict(side=side,mode=mode,steps=steps,step=step_best,seed=SEED,width=32,score=best,
                  parameters=sum(p.numel() for p in head.parameters()),fit_packets=len(a),validation_packets=len(b))
        with (root/f'{mode}.pt').open('xb') as stream:
            torch.save(dict(info=info,state=state),stream)
        wave.write_json(root/f'{mode}.json',info)
        print('STACK_FROZEN',side,mode,step_best,flush=True)


@torch.no_grad()
def predict(project,side,folder,models,batch):
    from . import dura_gain_stack as stack
    ids,rx,day=panel(project,side)
    parents=stack.Parents(project,side)
    teacher=identity.reader(project,side)
    heads=[]
    for m in stack.MODES:
        c=torch.load(models/f'{m}.pt',weights_only=True,map_location='cpu')
        if c['info']['side']!=side or c['info']['mode']!=m:
            raise ValueError('Wrong restored head domain or route')
        head=stack.Fusion(side,m,c['info']['width']).cuda().eval()
        head.load_state_dict(c['state'],strict=True)
        heads.append(head)
    y=torch.randn(2,256 if side=='wisig' else 8192,dtype=torch.complex64,device='cuda:0')
    parents.check(y)
    if teacher(y).shape!=(2,identity.CLASSES_PER_SIDE[side]):
        raise ValueError('Frozen default head contract failed')
    print('STACK_REAL_RECOGNIZER_SMOKE_PASS',side,flush=True)
    predictions,edits,relative=[],[],[]
    for scene in wave.SCENES:
        record=wave.load_npz(folder/f'{scene}.npz')
        if (str(record['side'])!=side or str(record['scene'])!=scene or any(
                not np.array_equal(record[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
            raise ValueError('Frozen test physical IDs changed')
        collected,change,amplitude=[],[],[]
        for a in range(0,len(ids),batch):
            raw=fit.arr_tensor(record['raw'][a:a+batch],'cuda:0')
            arms=parents.branches(raw)
            restored=(*arms,*(m(*arms) for m in heads))
            logits=[teacher(w) for w in restored]
            if not all(t.shape==(len(raw),identity.CLASSES_PER_SIDE[side]) and bool(t.isfinite().all()) for t in logits):
                raise FloatingPointError('Frozen head returned malformed decisions')
            collected.append(np.asarray([q.argmax(-1).tolist() for q in logits],dtype=np.int16))
            change.append(np.asarray([(w!=raw).any(-1).tolist() for w in restored]))
            base=arms[1] if side=='wisig' else arms[2]
            denom=stack.power(base).clamp_min(1e-8)
            amplitude.append(np.asarray([(stack.power(w-base)/denom).sqrt().flatten().tolist() for w in restored]))
        predictions.append(np.concatenate(collected,axis=-1))
        edits.append(np.concatenate(change,axis=-1).sum(-1))
        relative.append(np.concatenate(amplitude,axis=-1))
        print('STACK_PREDICTED',side,scene,len(ids),flush=True)
    wave.save_npz(folder/'predictions.npz',side=side,ids=ids,rx=rx,day=day,scenes=wave.SCENES,
                  modes=stack.READOUTS,predictions=np.stack(predictions),edits=np.stack(edits),relative=np.stack(relative))


def score(project,side,folder):
    from .dura_gain_stack import READOUTS
    ids,rx,day=panel(project,side)
    result=wave.load_npz(folder/'predictions.npz')
    values=result['predictions']
    if (str(result['side'])!=side or tuple(result['scenes'])!=wave.SCENES or tuple(result['modes'])!=READOUTS
            or values.shape!=(7,len(READOUTS),len(ids)) or values.min()<0 or values.max()>=identity.CLASSES_PER_SIDE[side]
            or any(not np.array_equal(result[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Missing fully frozen seven-scene matrix')
    hit=values==identity.source_truth(project,side,ids,rx)[None,None,:]
    summary={}
    for i,m in enumerate(READOUTS):
        cross={}
        for j,base in enumerate(READOUTS[:3]):
            delta=hit[:,i].astype(int)-hit[:,j].astype(int)
            cross[base]=dict(practical=wave.paired(delta[1:].mean(0),rx),low=wave.paired(delta[-1],rx),
                             improved=(delta>0).sum(1).tolist(),harmed=(delta<0).sum(1).tolist())
        correct=hit[:,i].sum(-1)
        summary[m]=dict(correct=correct.tolist(),total=int(correct[1:].sum()),comparisons=cross,
            clean_edited=int(result['edits'][0,i]),relative_rms=np.median(result['relative'][:,i],axis=1).tolist())
    wave.write_json(folder/'score.json',dict(side=side,n=len(ids),scenes=wave.SCENES,results=summary))
    print('STACK_INDEPENDENT_TRUTH_LAST_COMPLETE',side,len(ids),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','train','predict','score'))
    p.add_argument('side',choices=('wisig','lora'))
    p.add_argument('project',type=Path)
    p.add_argument('root',type=Path)
    p.add_argument('--models',type=Path)
    p.add_argument('--batch',type=int,default=16)
    p.add_argument('--steps',type=int,default=1500)
    a=p.parse_args()
    if a.stage=='prepare':prepare(a.project,a.side,a.root)
    elif a.stage=='train':train(a.project,a.side,a.root,a.steps,a.batch)
    elif a.stage=='predict':predict(a.project,a.side,a.root,a.models,a.batch)
    else:score(a.project,a.side,a.root)


if __name__=='__main__':
    main()

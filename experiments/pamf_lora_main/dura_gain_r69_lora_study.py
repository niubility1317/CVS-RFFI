"""LoRa-only verification of its historical W24 R69 adapter, chained to native real gain."""

import argparse
from pathlib import Path

import numpy as np
import torch

from . import adaptive_iq_frontend_study as bench
from . import conditioned_iq_recovery_identity as identity
from . import dura_gain_stack as core
from . import dura_gain_stack_study as base
from . import evidence_conditioned_study as fit

R69='20261122-phase1-lora-dura-r69-aligned-m2-r01'
SEED=2026121067
MODES=('raw','real_gain','r69_half','r69_then_gain','gain_then_r69','local_dose')


def panel(project):
    exclude=base.panel(project,'lora')[0]
    return base.panel(project,'lora',seed=SEED,exclude=exclude)


class Arms:
    def __init__(self,project):
        from experiments.cric_dura_comparison.bootstrap import activate,numerical_policy
        from experiments.cric_dura_comparison.io import read
        from .dura_real_gain_fit import activate_wisig_archive,lora_prior,LORA_GAIN
        numerical_policy()
        release=project/'releases'
        activate(read(release/f'{core.GAIN_RUN}-release'/'runtime.json'))
        old=release/f'{LORA_GAIN}-release'
        activate_wisig_archive(old)
        activate_wisig_archive(Path(read(old/'runtime.json')['w24_release_root']))
        _,contract,self.real=lora_prior(project)
        from .full_dura_r69_lora import load_model,load_utility
        from .lora_r69_w24_source_control import restore_packets
        self.model=load_model(project/'runs'/R69,contract,2026092702,'student','cuda:0')
        self.guard=load_utility(project/'runs'/R69,contract,2026092702,'cuda:0')
        self.restore=restore_packets

    def dura(self,y,*,force=False):
        waveform=np.from_dlpack(y.detach().contiguous().cpu().view(torch.float32)).view(np.complex64)
        readout,_=self.restore(waveform,self.guard,self.model,force=force)
        return fit.arr_tensor(readout,'cuda:0')

    def __call__(self,y):
        real=self.real(y)
        local=self.dura(y)
        return y,real,local,self.real(local),self.dura(real)


def estimate(head,arms):
    y,real,local,_,combined=arms
    proposal=head(y,real,real,combined,combined,combined)
    support=(combined-real).abs()>1e-9
    return real+core.shrink((proposal-real)*support,y,.04)


@torch.no_grad()
def cache(arms,bank,rows,batch):
    source=[bank[k][rows.tolist()].to('cuda:0',dtype=torch.complex64) for k in ('clean','left','right')]
    y=torch.cat(source)
    branches=[arms(q) for q in y.split(batch)]
    data=tuple(torch.cat(q) for q in zip(*branches,strict=True))
    clean=(torch.arange(len(y),device='cuda:0')<len(rows))[:,None]
    return (*data,source[0].repeat(3,1),clean)


def train(project,root,batch,steps):
    torch.manual_seed(SEED)
    arms=Arms(project)
    source=project/'runs'/base.U_RUN['lora']/'legal-source-pairs.pt'
    bank=torch.load(str(source),map_location='cpu',mmap=True,weights_only=True)
    group_rows=bank['source_group_rows']
    groups=np.asarray(group_rows.tolist() if torch.is_tensor(group_rows) else group_rows)
    a,b=base.source_partitions(groups,'lora')
    if len(set(bank['physical_u_rows']))!=len(groups):
        raise ValueError('Duplicate source physical rows')
    with torch.no_grad():
        probe=bank['left'][b[:2].tolist()].cuda()
        forced=arms.dura(probe,force=True)
        if not bool(forced.isfinite().all()) or not bool((forced!=probe).any()):
            raise ValueError('Historical adapter smoke did not exercise the native projection')
    print('R69_LOCAL_CHECKPOINT_SMOKE_PASS',flush=True)
    train,valid=(cache(arms,bank,part,batch) for part in (a,b))
    head=core.Fusion('lora','tail').cuda()
    optimizer=torch.optim.AdamW(head.parameters(),lr=.0014,weight_decay=.002)
    scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,steps,eta_min=.0001)
    best,state,best_step=float('inf'),None,None
    def criterion(data,ix):
        raw,real,*other=(x[ix] for x in data)
        return core.objective(estimate(head,(raw,real,*other[:3])),real,raw,*other[3:])
    for step in range(1,steps+1):
        ix=torch.randint(len(train[0]),(batch,),device='cuda:0')
        optimizer.zero_grad(set_to_none=True)
        loss=criterion(train,ix)
        if not bool(loss.isfinite()):
            raise FloatingPointError('Nonfinite source objective')
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
        optimizer.step()
        scheduler.step()
        if step==1 or step%100==0 or step==steps:
            with torch.no_grad():
                parts=torch.arange(len(valid[0]),device='cuda:0').split(batch)
                val=sum(float(criterion(valid,q))*len(q) for q in parts)/len(valid[0])
            if val<best:
                best,best_step,state=val,step,{k:v.detach().cpu().clone() for k,v in head.state_dict().items()}
            print('R69_LOCAL_FIT',step,steps,float(loss),val,flush=True)
    config=dict(mode='lora_r69_local_dose',side='lora',steps=steps,best_step=best_step,paired_loss=best,seed=SEED)
    with (root/'head.pt').open('xb') as stream:
        torch.save(dict(config=config,state=state),stream)
    bench.write_json(root/'fit.json',config)
    print('R69_LOCAL_FROZEN',best_step,flush=True)


@torch.no_grad()
def predict(project,folder,model,batch):
    arms=Arms(project)
    teacher=identity.reader(project,'lora')
    checkpoint=torch.load(model/'head.pt',weights_only=True,map_location='cpu')
    if checkpoint['config']['mode']!='lora_r69_local_dose' or checkpoint['config']['side']!='lora':
        raise ValueError('Wrong source checkpoint')
    head=core.Fusion('lora','tail').cuda().eval()
    head.load_state_dict(checkpoint['state'],strict=True)
    ids,rx,day=panel(project)
    x=torch.randn(2,8192,dtype=torch.complex64,device='cuda:0')
    test=arms(x)
    if any(teacher(t).shape!=(2,identity.CLASSES_PER_SIDE['lora']) for t in (*test,estimate(head,test))):
        raise ValueError('Frozen default head failed')
    print('R69_LOCAL_REAL_HEAD_SMOKE_PASS',flush=True)
    runs,amplitude=[],[]
    for scene in bench.SCENES:
        data=bench.load_npz(folder/f'{scene}.npz')
        if str(data['scene'])!=scene or any(not np.array_equal(data[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True)):
            raise ValueError('Unexpected source physical panel')
        result,edits=[],[]
        for pos in range(0,len(ids),batch):
            raw=fit.arr_tensor(data['raw'][pos:pos+batch],'cuda:0')
            pieces=arms(raw)
            candidates=(*pieces,estimate(head,pieces))
            logits=[teacher(q) for q in candidates]
            if any(not bool(q.isfinite().all()) for q in logits):
                raise FloatingPointError('Native head returned nonfinite values')
            result.append(np.asarray([q.argmax(-1).tolist() for q in logits],dtype=np.int16))
            edits.append(np.asarray([(core.power(q-pieces[1])/core.power(pieces[1]).clamp_min(1e-8)).sqrt().flatten().tolist()
                                     for q in candidates]))
        runs.append(np.concatenate(result,axis=1))
        amplitude.append(np.concatenate(edits,axis=1))
        print('R69_LOCAL_PREDICTED',scene,len(ids),flush=True)
    bench.save_npz(folder/'prediction.npz',ids=ids,rx=rx,day=day,modes=MODES,scenes=bench.SCENES,
                   predictions=np.stack(runs),rms=np.stack(amplitude))


def score(project,folder):
    ids,rx,day=panel(project)
    a=bench.load_npz(folder/'prediction.npz')
    pred=a['predictions']
    if (tuple(a['modes'])!=MODES or tuple(a['scenes'])!=bench.SCENES or pred.shape!=(7,len(MODES),len(ids))
            or pred.min()<0 or pred.max()>=identity.CLASSES_PER_SIDE['lora']
            or any(not np.array_equal(a[k],v) for k,v in zip(('ids','rx','day'),(ids,rx,day),strict=True))):
        raise ValueError('Seven views and every readout must be frozen')
    hit=pred==identity.source_truth(project,'lora',ids,rx)[None,None,:]
    out={}
    for i,m in enumerate(MODES):
        d=hit[:,i].astype(int)-hit[:,1].astype(int)
        out[m]=dict(total=int(hit[1:,i].sum()),correct=hit[:,i].sum(1).tolist(),
                    gain=bench.paired(d[1:].mean(0),rx),low=bench.paired(d[-1],rx),
                    improved=(d>0).sum(1).tolist(),harmed=(d<0).sum(1).tolist(),
                    rms=np.median(a['rms'][:,i],axis=1).tolist())
    bench.write_json(folder/'score.json',dict(side='lora',n=len(ids),modes=MODES,views=bench.SCENES,results=out))
    print('R69_LOCAL_INDEPENDENT_TRUTH_LAST_COMPLETE',len(ids),flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('stage',choices=('prepare','train','predict','score'))
    p.add_argument('project',type=Path)
    p.add_argument('folder',type=Path)
    p.add_argument('--model',type=Path)
    p.add_argument('--steps',type=int,default=1000)
    p.add_argument('--batch',type=int,default=16)
    a=p.parse_args()
    if a.stage=='prepare':base.prepare(a.project,'lora',a.folder,panel(a.project))
    elif a.stage=='train':train(a.project,a.folder,a.batch,a.steps)
    elif a.stage=='predict':predict(a.project,a.folder,a.model,a.batch)
    else:score(a.project,a.folder)


if __name__=='__main__':
    main()

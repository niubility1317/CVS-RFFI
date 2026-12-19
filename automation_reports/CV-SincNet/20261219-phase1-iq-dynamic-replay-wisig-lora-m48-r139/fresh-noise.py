"""Frozen source diagnostic. Same packets and channels, only the noise is redrawn."""
import json
import sys
import numpy as np
import torch
import dynamic_replay_run as r
from dynamic_replay import Recovery,config,select,prediction,ARMS,group
from margin_transfer import rms
from fit import policy,load
from predict import decide

b=r.b


@torch.no_grad()
def run(side,index):
    if side=="wisig":
        import rx_run
        rx_run.bind()
    readers={}
    for lead in ARMS[::4]:
        root=b.RUNS/r.RUN/side/lead
        meta=b.read(root/"frozen.json")
        assert all(meta[k]==v for k,v in r.metadata(side,lead).items())
        model=load(root/"final.pt",Recovery(lead,b.N[side])).eval().requires_grad_(False)
        if lead==ARMS[0]:
            physical=model.parent
        else:
            current=model.parent.state_dict()
            assert all(torch.equal(v,current[k]) for k,v in physical.state_dict().items())
        readers[lead]=model.risk.cuda()
    physical.cuda()
    model.parent=physical
    ref,exact,_=b.get_reader(side)
    watch=r.FrozenStudy("FG04")
    watch.begin_reader(ref)
    root=b.RUNS/r.stored.RUN/side
    cached=torch.load(str(root/f"shard{index}.pt"),map_location='cpu',mmap=True,weights_only=True)
    assert cached['meta']==r.stored.metadata(side,'RWR0') and cached['index']==index
    data=cached['data']
    left,right,single=r.stored.paired_indices(data[-1])
    ids=data[-1][left]
    assert ids.shape==(2700,4)
    order=(ids[:,0]*37+ids[:,2]).argsort()
    original=torch.cat((left[order],right[order]))
    feats,delta,_,target=data[:4]
    features=[feats[original].cuda(),delta[original].cuda(),r.stable.signed(target[original,:,0].long()).cuda()]
    rng=torch.Generator(device="cuda").manual_seed(2026123391+index)
    pool=[]
    replay=[]
    at=0
    for x,y,s,info in r.exposures(side,index):
        assert torch.equal(info.cpu(),data[-1][at:at+len(info)])
        at+=len(info)
        if int(info[0,2])>=18:
            continue
        label=decide(ref,exact(x),side)
        sigma=rms(y-s)
        obs=[]
        for _ in range(2):
            z=s+sigma*torch.randn(s.shape,dtype=s.dtype,device=s.device,generator=rng)
            a,edits,c,d=model.observe(z)
            waves=torch.cat((a[:,None],edits),1)
            pred=torch.cat([decide(ref,exact(q),side) for q in waves.flatten(0,1).split(70)])
            correct=(pred.view(len(z),7)==label[:,None]).long()
            obs.append((c,d,correct[:,1:]-correct[:,:1]))
        pool.append([torch.stack(t,0) for t in zip(*obs,strict=True)])
        replay.append(info)
    assert at==5550
    observed=torch.cat(replay)
    perm=(observed[:,0]*37+observed[:,2]).argsort()
    assert torch.equal(ids[order],observed[perm].cpu())
    fresh=[torch.cat(t,1)[:,perm].flatten(0,1) for t in zip(*pool,strict=True)]
    watch.end_reader(ref)
    rows=[]
    for name,(x,d,outcome) in [('original',features),('fresh',fresh)]:
        tx=torch.cat((outcome.new_zeros(len(x),1),outcome),dim=1)
        a0,a1=outcome.chunk(2)
        flip=(a0*a1<0)[None]
        i,j=torch.triu_indices(7,7,offset=1,device=x.device)
        strength=tx[:,i]-tx[:,j]
        held=torch.arange(5,device=x.device)[:,None]==ids[order,1].cuda()[None].repeat(1,2)
        for lead,net in readers.items():
            wins=torch.cat([net(x[sl:sl+256],d[sl:sl+256])[-1] for sl in range(0,len(x),256)],1)
            assert torch.isfinite(wins).all()
            correct=(wins[:,:,i,j]-wins[:,:,j,i])*strength[None]>0
            odds=wins[:,:,1:,0].clamp_min(1.e-9).log()-wins[:,:,0,1:].clamp_min(1.e-9).log()
            gap=(odds[:,:2700]-odds[:,2700:])*a0[None]
            for relation,use in [('excluded',held),('in_training',~held)]:
                mask=use[:,:2700,None]&flip
                contested=use[:,:,None]&(strength!=0)[None]&(i>0)
                against=use[:,:,None]&(strength!=0)[None]&(i==0)
                def n(t):
                    return int(t.sum())
                rows.append(dict(side=side,shard=index,group=lead,noise=name,heads=relation,
                  pairs=2700,flips=n(mask),flip_correct=n(mask&(gap>0)),
                  decisions=n(contested),correct=n(contested&correct),
                  keep_decisions=n(against),keep_correct=n(against&correct),
                  fix_events=n(outcome==1),harm_events=n(outcome==-1)))
    print(json.dumps(rows,allow_nan=False))


if __name__=="__main__":
    policy()
    run(sys.argv[1],int(sys.argv[2]))
